"""Runner.resume: wait-state input, executor retries, drift checks, leases and concurrency."""

from __future__ import annotations

import logging
from collections.abc import Callable
from datetime import timedelta
from typing import Any

import pydantic
import pytest
from pydantic import BaseModel, Field, create_model

from statewalk.context import WorkflowContext, context_class_name
from statewalk.engine import Runner
from statewalk.errors import (
    ContextRestoreError,
    ContextVersionError,
    DefinitionMismatchError,
    InvalidResumeInputError,
    LeaseLostError,
    RunBusyError,
    RunNotFoundError,
    RunNotResumableError,
    StoreError,
)
from statewalk.interfaces import Router, StateExecutor
from statewalk.machine import StateMachine
from statewalk.records import (
    ChosenBy,
    RunResult,
    RunRow,
    RunStatus,
    RunUpdate,
    StepKind,
)
from statewalk.store.base import Store


class Flow(WorkflowContext):
    log: list[str] = Field(default_factory=list)
    approved: bool = False
    note: str = ""


class FlowRenamed(Flow):
    """Same fields as Flow under another class name (context class drift)."""


class Approval(BaseModel):
    approved: bool
    note: str = ""


class Decision(BaseModel):
    """Same shape as Approval under another name (wait input model drift)."""

    approved: bool
    note: str = ""


class Fn(StateExecutor[Any]):
    """Wrap a plain function as a StateExecutor."""

    def __init__(self, fn: Callable[[Any], Any]) -> None:
        self._fn = fn

    def execute(self, ctx: Any) -> Any:
        return self._fn(ctx)


class ApprovalRouter(Router[Any]):
    """Loops back to the gate until the context is approved, then ends the loop."""

    def route(self, ctx: Any) -> str:
        return "done" if ctx.approved else "gate"


class PickRouter(Router[Any]):
    """Raises for the note 'boom'; otherwise chooses by approval."""

    def route(self, ctx: Any) -> str:
        if ctx.note == "boom":
            raise RuntimeError("router boom")
        return "finish" if ctx.approved else "alt"


class FlakyStore(Store):
    """Delegates to a real store; can refuse the next commit with a StoreError."""

    def __init__(self, inner: Store) -> None:
        self.inner = inner
        self.fail_next_commit = False

    def create_run(self, row: RunRow) -> None:
        self.inner.create_run(row)

    def get_run(self, run_id: str) -> RunRow | None:
        return self.inner.get_run(run_id)

    def commit(
        self,
        run_id: str,
        *,
        expected_revision: int,
        update: RunUpdate,
        steps: Any = (),
        transitions: Any = (),
    ) -> RunRow:
        if self.fail_next_commit:
            self.fail_next_commit = False
            raise StoreError("injected store failure")
        return self.inner.commit(
            run_id,
            expected_revision=expected_revision,
            update=update,
            steps=steps,
            transitions=transitions,
        )

    def list_runs(self, *, status: RunStatus | None = None, machine_name: str | None = None) -> Any:
        return self.inner.list_runs(status=status, machine_name=machine_name)

    def get_history(self, run_id: str) -> Any:
        return self.inner.get_history(run_id)


def _log(name: str) -> Fn:
    return Fn(lambda ctx: ctx.model_copy(update={"log": [*ctx.log, name]}))


def _approval_machine(
    *,
    name: str = "approval",
    gate: str = "gate",
    context_type: type[Flow] = Flow,
    input_type: type[BaseModel] = Approval,
    max_steps: int | None = None,
) -> StateMachine[Any]:
    machine: StateMachine[Any] = StateMachine(
        name, context_type=context_type, start="prep", max_steps=max_steps
    )
    machine.add_state("prep", _log("prep"), next=[gate])
    machine.add_wait(gate, input_type=input_type, next=["finish"])
    machine.add_state("finish", _log("finish"))
    machine.validate()
    return machine


def _removed_gate_machine() -> StateMachine[Flow]:
    machine: StateMachine[Flow] = StateMachine("approval", context_type=Flow, start="prep")
    machine.add_state("prep", _log("prep"), next=["finish"])
    machine.add_state("finish", _log("finish"))
    machine.validate()
    return machine


def _two_gate_machine() -> StateMachine[Flow]:
    machine: StateMachine[Flow] = StateMachine("two-gate", context_type=Flow, start="prep")
    machine.add_state("prep", _log("prep"), next=["gate1"])
    machine.add_wait("gate1", input_type=Approval, next=["mid"])
    machine.add_state("mid", _log("mid"), next=["gate2"])
    machine.add_wait("gate2", input_type=Approval, next=["finish"])
    machine.add_state("finish", _log("finish"))
    machine.validate()
    return machine


def _wait_chain_machine() -> StateMachine[Flow]:
    machine: StateMachine[Flow] = StateMachine("chain", context_type=Flow, start="prep")
    machine.add_state("prep", _log("prep"), next=["gate1"])
    machine.add_wait("gate1", input_type=Approval, next=["gate2"])
    machine.add_wait("gate2", input_type=Approval, next=["finish"])
    machine.add_state("finish", _log("finish"))
    machine.validate()
    return machine


def _terminal_gate_machine() -> StateMachine[Flow]:
    machine: StateMachine[Flow] = StateMachine("terminal", context_type=Flow, start="prep")
    machine.add_state("prep", _log("prep"), next=["gate"])
    machine.add_wait("gate", input_type=Approval)
    machine.validate()
    return machine


def _loop_machine() -> StateMachine[Flow]:
    machine: StateMachine[Flow] = StateMachine("loop", context_type=Flow, start="prep")
    machine.add_state("prep", _log("prep"), next=["gate"])
    machine.add_wait("gate", input_type=Approval, next=["gate", "done"], router=ApprovalRouter())
    machine.add_state("done", _log("done"))
    machine.validate()
    return machine


def _router_machine() -> StateMachine[Flow]:
    machine: StateMachine[Flow] = StateMachine("picker", context_type=Flow, start="prep")
    machine.add_state("prep", _log("prep"), next=["gate"])
    machine.add_wait("gate", input_type=Approval, next=["finish", "alt"], router=PickRouter())
    machine.add_state("finish", _log("finish"))
    machine.add_state("alt", _log("alt"))
    machine.validate()
    return machine


def _bad_merge_machine() -> StateMachine[Flow]:
    def bad_merge(ctx: Flow, _: BaseModel) -> Flow:
        return ctx.model_copy(update={"approved": "not a bool"})

    machine: StateMachine[Flow] = StateMachine("bad-merge", context_type=Flow, start="prep")
    machine.add_state("prep", _log("prep"), next=["gate"])
    machine.add_wait("gate", input_type=Approval, next=["finish"], merge=bad_merge)
    machine.add_state("finish", _log("finish"))
    machine.validate()
    return machine


def _three_states(max_steps: int | None) -> StateMachine[Flow]:
    machine: StateMachine[Flow] = StateMachine(
        "capped", context_type=Flow, start="a", max_steps=max_steps
    )
    machine.add_state("a", _log("a"), next=["b"])
    machine.add_state("b", _log("b"), next=["c"])
    machine.add_state("c", _log("c"))
    machine.validate()
    return machine


def _flaky_machine(calls: list[int]) -> StateMachine[Flow]:
    def flaky(ctx: Flow) -> Flow:
        calls.append(len(calls) + 1)
        if len(calls) == 1:
            raise RuntimeError("first attempt fails")
        return ctx.model_copy(update={"log": [*ctx.log, "flaky"]})

    machine: StateMachine[Flow] = StateMachine("flaky", context_type=Flow, start="prep")
    machine.add_state("prep", _log("prep"), next=["flaky"])
    machine.add_state("flaky", Fn(flaky), next=["finish"])
    machine.add_state("finish", _log("finish"))
    machine.validate()
    return machine


def _snapshot(store: Store, run_id: str) -> tuple[RunRow | None, Any]:
    """The stored row plus its history: equal snapshots mean nothing was written."""
    return store.get_run(run_id), store.get_history(run_id)


def _rewrite(store: Store, row: RunRow, **changes: Any) -> RunRow:
    """Simulate an out-of-band write: commit the row's fields with some values replaced."""
    fields: dict[str, Any] = {
        "status": row.status,
        "position": row.position,
        "context_json": row.context_json,
        "step_count": row.step_count,
        "lease_owner": row.lease_owner,
        "lease_expires_at": row.lease_expires_at,
        "error_json": row.error_json,
        "context_schema_hash": row.context_schema_hash,
        "pydantic_version": row.pydantic_version,
        "context_class": row.context_class,
        "context_version": row.context_version,
        "updated_at": row.updated_at,
    }
    fields.update(changes)
    return store.commit(row.run_id, expected_revision=row.revision, update=RunUpdate(**fields))


def _pause_at_gate(store: Any, run_id: Callable[[], str]) -> tuple[Runner[Any], str]:
    runner: Runner[Any] = Runner(_approval_machine(), store)
    rid = run_id()
    paused = runner.run(rid, Flow())
    assert paused.status is RunStatus.WAITING
    return runner, rid


# ----- wait-state input (AC-006) --------------------------------------------------------


@pytest.mark.ac("AC-006")
def test_resume_at_wait_state_continues_with_typed_context_and_input(
    store: Any, run_id: Callable[[], str]
) -> None:
    runner, rid = _pause_at_gate(store, run_id)
    assert runner.get_run(rid).expects == context_class_name(Approval)

    result = runner.resume(rid, Approval(approved=True, note="ok"))

    assert result.status is RunStatus.COMPLETED
    assert isinstance(result.context, Flow)
    assert result.context.approved is True
    assert result.context.note == "ok"
    assert result.context.log == ["prep", "finish"]
    assert result.position is None
    assert result.error is None
    assert runner.get_run(rid).lease_owner is None


def test_resume_accepts_mapping_input(store: Any, run_id: Callable[[], str]) -> None:
    runner, rid = _pause_at_gate(store, run_id)

    result = runner.resume(rid, {"approved": True})

    assert result.status is RunStatus.COMPLETED
    assert result.context.approved is True


@pytest.mark.ac("AC-006")
@pytest.mark.parametrize(
    "supplied",
    [
        pytest.param(None, id="missing-input"),
        pytest.param({"note": "no approval"}, id="missing-field"),
        pytest.param({"approved": True, "extra": 1}, id="unexpected-field"),
        pytest.param({"approved": "maybe"}, id="wrong-type-value"),
        pytest.param(5, id="not-a-mapping"),
        pytest.param(Decision(approved=True), id="wrong-model-instance"),
    ],
)
def test_invalid_resume_input_leaves_run_waiting_and_unchanged(
    store: Any, run_id: Callable[[], str], supplied: Any
) -> None:
    runner, rid = _pause_at_gate(store, run_id)
    before = _snapshot(store, rid)

    with pytest.raises(InvalidResumeInputError):
        runner.resume(rid, supplied)

    assert _snapshot(store, rid) == before
    assert runner.get_run(rid).status is RunStatus.WAITING


@pytest.mark.ac("AC-006")
@pytest.mark.filterwarnings("ignore:Pydantic serializer warnings:UserWarning")
def test_merged_context_that_does_not_validate_is_refused(
    store: Any, run_id: Callable[[], str]
) -> None:
    runner: Runner[Any] = Runner(_bad_merge_machine(), store)
    rid = run_id()
    runner.run(rid, Flow())
    before = _snapshot(store, rid)

    with pytest.raises(InvalidResumeInputError):
        runner.resume(rid, Approval(approved=True))

    assert _snapshot(store, rid) == before


def test_input_on_executor_resume_is_rejected(store: Any, run_id: Callable[[], str]) -> None:
    runner: Runner[Any] = Runner(_flaky_machine([]), store)
    rid = run_id()
    assert runner.run(rid, Flow()).status is RunStatus.FAILED
    before = _snapshot(store, rid)

    with pytest.raises(InvalidResumeInputError):
        runner.resume(rid, Approval(approved=True))

    assert _snapshot(store, rid) == before


# ----- unknown and completed runs -------------------------------------------------------


def test_unknown_run_id_raises_not_found(store: Any) -> None:
    runner: Runner[Any] = Runner(_approval_machine(), store)

    with pytest.raises(RunNotFoundError):
        runner.resume("no-such-run", Approval(approved=True))
    assert store.list_runs() == []


def test_run_of_another_machine_is_not_found(store: Any, run_id: Callable[[], str]) -> None:
    _, rid = _pause_at_gate(store, run_id)
    other: Runner[Any] = Runner(_approval_machine(name="other"), store)

    with pytest.raises(RunNotFoundError):
        other.resume(rid, Approval(approved=True))


def test_completed_run_is_not_resumable(store: Any, run_id: Callable[[], str]) -> None:
    runner, rid = _pause_at_gate(store, run_id)
    assert runner.resume(rid, Approval(approved=True)).status is RunStatus.COMPLETED
    before = _snapshot(store, rid)

    with pytest.raises(RunNotResumableError):
        runner.resume(rid, Approval(approved=True))

    assert _snapshot(store, rid) == before


# ----- resume record and commit shape (AC-009) ------------------------------------------


@pytest.mark.ac("AC-009")
def test_resume_writes_resume_record_with_input_and_merged_snapshot(
    store: Any, run_id: Callable[[], str]
) -> None:
    runner, rid = _pause_at_gate(store, run_id)

    runner.resume(rid, Approval(approved=True, note="ok"))

    history = runner.history(rid)
    assert [(s.kind, s.state) for s in history.steps] == [
        (StepKind.EXECUTOR, "prep"),
        (StepKind.WAIT, "gate"),
        (StepKind.RESUME, "gate"),
        (StepKind.EXECUTOR, "finish"),
    ]
    resume_step = history.steps[2]
    assert resume_step.input == {"approved": True, "note": "ok"}
    assert resume_step.error is None
    assert resume_step.started_at == resume_step.ended_at
    assert resume_step.duration_s == 0.0
    assert isinstance(resume_step.context, Flow)
    assert resume_step.context.approved is True
    assert [s.seq for s in history.steps] == [1, 2, 3, 4]
    assert [(t.from_state, t.to_state, t.chosen_by, t.step_seq) for t in history.transitions] == [
        ("prep", "gate", ChosenBy.STATIC, 1),
        ("gate", "finish", ChosenBy.STATIC, 3),
    ]
    assert runner.get_run(rid).step_count == 2


# ----- executor retry (AC-012) ----------------------------------------------------------


@pytest.mark.ac("AC-012")
def test_failed_executor_resumes_and_completes(store: Any, run_id: Callable[[], str]) -> None:
    calls: list[int] = []
    runner: Runner[Any] = Runner(_flaky_machine(calls), store)
    rid = run_id()

    failed = runner.run(rid, Flow())
    assert failed.status is RunStatus.FAILED
    assert failed.position == "flaky"
    assert failed.context.log == ["prep"]

    result = runner.resume(rid)

    assert result.status is RunStatus.COMPLETED
    assert result.context.log == ["prep", "flaky", "finish"]
    info = runner.get_run(rid)
    assert info.status is RunStatus.COMPLETED
    assert info.error is None
    assert info.step_count == 4
    assert [s.state for s in runner.history(rid).steps] == ["prep", "flaky", "flaky", "finish"]
    assert len(calls) == 2


# ----- step cap and loops (AC-013) ------------------------------------------------------


@pytest.mark.ac("AC-013")
def test_step_cap_failure_resumes_under_larger_cap(store: Any, run_id: Callable[[], str]) -> None:
    rid = run_id()
    capped: Runner[Any] = Runner(_three_states(max_steps=2), store)
    failed = capped.run(rid, Flow())
    assert failed.status is RunStatus.FAILED
    assert failed.error is not None and failed.error.type == "MaxStepsExceeded"
    assert failed.position == "c"

    still_capped = capped.resume(rid)
    assert still_capped.status is RunStatus.FAILED
    assert capped.get_run(rid).step_count == 2

    raised: Runner[Any] = Runner(_three_states(max_steps=10), store)
    result = raised.resume(rid)

    assert result.status is RunStatus.COMPLETED
    assert result.context.log == ["a", "b", "c"]
    assert raised.get_run(rid).step_count == 3


@pytest.mark.ac("AC-013")
def test_loop_without_cap_ends_when_router_ends_it(store: Any, run_id: Callable[[], str]) -> None:
    runner: Runner[Any] = Runner(_loop_machine(), store)
    rid = run_id()
    assert runner.run(rid, Flow()).status is RunStatus.WAITING

    for _ in range(2):
        paused = runner.resume(rid, Approval(approved=False))
        assert paused.status is RunStatus.WAITING
        assert paused.position == "gate"

    result = runner.resume(rid, Approval(approved=True, note="done"))

    assert result.status is RunStatus.COMPLETED
    assert result.context.log == ["prep", "done"]
    assert runner.get_run(rid).step_count == 2  # waits never count as steps
    hops = [(t.from_state, t.to_state, t.chosen_by) for t in runner.history(rid).transitions]
    assert hops == [
        ("prep", "gate", ChosenBy.STATIC),
        ("gate", "gate", ChosenBy.ROUTER),
        ("gate", "gate", ChosenBy.ROUTER),
        ("gate", "done", ChosenBy.ROUTER),
    ]


# ----- drift checks (AC-008) ------------------------------------------------------------


def _assert_drift_refused(
    store: Any, rid: str, bad: Runner[Any], error: type[Exception]
) -> None:
    before = _snapshot(store, rid)
    with pytest.raises(error):
        bad.resume(rid, Approval(approved=True))
    assert _snapshot(store, rid) == before


@pytest.mark.ac("AC-008")
def test_renamed_state_is_refused(store: Any, run_id: Callable[[], str]) -> None:
    _, rid = _pause_at_gate(store, run_id)
    bad: Runner[Any] = Runner(_approval_machine(gate="approve"), store)

    _assert_drift_refused(store, rid, bad, DefinitionMismatchError)


@pytest.mark.ac("AC-008")
def test_removed_state_is_refused(store: Any, run_id: Callable[[], str]) -> None:
    _, rid = _pause_at_gate(store, run_id)
    bad: Runner[Any] = Runner(_removed_gate_machine(), store)

    _assert_drift_refused(store, rid, bad, DefinitionMismatchError)


@pytest.mark.ac("AC-008")
def test_changed_wait_input_model_name_is_refused(store: Any, run_id: Callable[[], str]) -> None:
    _, rid = _pause_at_gate(store, run_id)
    bad: Runner[Any] = Runner(_approval_machine(input_type=Decision), store)

    before = _snapshot(store, rid)
    with pytest.raises(DefinitionMismatchError):
        bad.resume(rid, Decision(approved=True))
    assert _snapshot(store, rid) == before


@pytest.mark.ac("AC-008")
def test_changed_context_class_name_is_refused(store: Any, run_id: Callable[[], str]) -> None:
    _, rid = _pause_at_gate(store, run_id)
    bad: Runner[Any] = Runner(_approval_machine(context_type=FlowRenamed), store)

    _assert_drift_refused(store, rid, bad, DefinitionMismatchError)


@pytest.mark.ac("AC-008")
def test_schema_version_bump_is_refused(
    store: Any, run_id: Callable[[], str], monkeypatch: pytest.MonkeyPatch
) -> None:
    _, rid = _pause_at_gate(store, run_id)
    monkeypatch.setattr(Flow, "schema_version", 2)
    bad: Runner[Any] = Runner(_approval_machine(), store)

    _assert_drift_refused(store, rid, bad, ContextVersionError)


@pytest.mark.ac("AC-008")
def test_schema_change_without_version_bump_is_refused_same_pydantic(
    store: Any, run_id: Callable[[], str]
) -> None:
    _, rid = _pause_at_gate(store, run_id)
    changed = create_model("Flow", __base__=Flow, __module__=__name__, extra_value=(int, 0))
    changed.__qualname__ = "Flow"
    bad: Runner[Any] = Runner(_approval_machine(context_type=changed), store)

    before = _snapshot(store, rid)
    with pytest.raises(ContextVersionError, match="schema_version"):
        bad.resume(rid, Approval(approved=True))
    assert _snapshot(store, rid) == before


@pytest.mark.ac("AC-008")
def test_unrestorable_stored_json_is_refused(store: Any, run_id: Callable[[], str]) -> None:
    runner, rid = _pause_at_gate(store, run_id)
    row = store.get_run(rid)
    assert row is not None
    _rewrite(store, row, context_json='{"approved": "maybe"}')
    before = _snapshot(store, rid)

    with pytest.raises(ContextRestoreError, match="Flow"):
        runner.resume(rid, Approval(approved=True))

    assert _snapshot(store, rid) == before


@pytest.mark.ac("AC-008")
def test_pydantic_upgrade_warns_proceeds_and_refreshes_stamp(
    store: Any, run_id: Callable[[], str], caplog: pytest.LogCaptureFixture
) -> None:
    runner: Runner[Any] = Runner(_two_gate_machine(), store)
    rid = run_id()
    assert runner.run(rid, Flow()).status is RunStatus.WAITING
    row = store.get_run(rid)
    assert row is not None
    _rewrite(store, row, pydantic_version="0.0.0-old", context_schema_hash="stale-hash")

    caplog.set_level(logging.WARNING, logger="statewalk")
    first = runner.resume(rid, Approval(approved=True))

    assert first.status is RunStatus.WAITING
    assert first.position == "gate2"
    warnings = [r for r in caplog.records if r.levelno == logging.WARNING]
    assert len(warnings) == 1
    stored = store.get_run(rid)
    assert stored is not None
    assert stored.pydantic_version == pydantic.VERSION
    assert stored.context_schema_hash == _two_gate_machine().schema_hash

    caplog.clear()
    caplog.set_level(logging.WARNING, logger="statewalk")
    second = runner.resume(rid, Approval(approved=True))

    assert second.status is RunStatus.COMPLETED
    assert [r for r in caplog.records if r.levelno == logging.WARNING] == []


@pytest.mark.ac("AC-008")
def test_pydantic_upgrade_with_invalid_stored_context_is_refused(
    store: Any, run_id: Callable[[], str]
) -> None:
    runner, rid = _pause_at_gate(store, run_id)
    row = store.get_run(rid)
    assert row is not None
    _rewrite(
        store,
        row,
        pydantic_version="0.0.0-old",
        context_schema_hash="stale-hash",
        context_json='{"approved": "maybe"}',
    )

    with pytest.raises(ContextRestoreError):
        runner.resume(rid, Approval(approved=True))


# ----- leases, crashes and force (DES-001) ----------------------------------------------


def _interrupted_run(
    store: Any, run_id: Callable[[], str], clock: Any
) -> tuple[Runner[Any], FlakyStore, str, str]:
    """A run whose drive commit failed after the lease was taken: left running, lease live."""
    flaky = FlakyStore(store)
    runner: Runner[Any] = Runner(_approval_machine(), flaky, clock=clock)
    rid = run_id()
    flaky.fail_next_commit = True
    with pytest.raises(StoreError):
        runner.run(rid, Flow())
    row = store.get_run(rid)
    assert row is not None
    assert row.status is RunStatus.RUNNING
    assert row.lease_owner is not None
    return runner, flaky, rid, row.lease_owner


def test_crash_interrupted_run_is_busy_until_lease_expires(
    store: Any, run_id: Callable[[], str], clock: Any
) -> None:
    runner, _, rid, _ = _interrupted_run(store, run_id, clock)
    before = _snapshot(store, rid)

    with pytest.raises(RunBusyError, match="leased until"):
        runner.resume(rid, Approval(approved=True))
    assert _snapshot(store, rid) == before

    clock.advance(timedelta(minutes=59))
    with pytest.raises(RunBusyError):
        runner.resume(rid)
    assert _snapshot(store, rid) == before

    clock.advance(timedelta(minutes=1))
    paused = runner.resume(rid)
    assert paused.status is RunStatus.WAITING
    assert paused.position == "gate"
    done = runner.resume(rid, Approval(approved=True))
    assert done.status is RunStatus.COMPLETED


def test_force_takes_over_live_lease_immediately(
    store: Any, run_id: Callable[[], str], clock: Any
) -> None:
    runner, _, rid, old_owner = _interrupted_run(store, run_id, clock)
    before = store.get_run(rid)
    assert before is not None

    paused = runner.resume(rid, force=True)

    assert paused.status is RunStatus.WAITING
    after = store.get_run(rid)
    assert after is not None
    assert after.lease_owner != old_owner
    assert after.revision == before.revision + 2  # claim commit, then the drive commit


def test_null_lease_running_row_resumes_without_force(
    store: Any, run_id: Callable[[], str], clock: Any
) -> None:
    runner, _, rid, _ = _interrupted_run(store, run_id, clock)
    row = store.get_run(rid)
    assert row is not None
    _rewrite(store, row, lease_owner=None, lease_expires_at=None)

    paused = runner.resume(rid)

    assert paused.status is RunStatus.WAITING
    assert paused.position == "gate"


@pytest.mark.ac("AC-017")
def test_superseded_process_gets_lease_lost(store: Any, run_id: Callable[[], str]) -> None:
    attempts: list[int] = []
    rid = run_id()

    def b_step(ctx: Flow) -> Flow:
        attempts.append(len(attempts) + 1)
        if len(attempts) == 1:
            raise RuntimeError("first attempt fails")
        # Another process takes the run over while this call is still executing.
        current = store.get_run(rid)
        assert current is not None
        _rewrite(store, current, lease_owner="takeover-owner")
        return ctx.model_copy(update={"log": [*ctx.log, "b"]})

    machine: StateMachine[Flow] = StateMachine("takeover", context_type=Flow, start="a")
    machine.add_state("a", _log("a"), next=["b"])
    machine.add_state("b", Fn(b_step))
    machine.validate()
    runner: Runner[Any] = Runner(machine, store)
    assert runner.run(rid, Flow()).status is RunStatus.FAILED

    with pytest.raises(LeaseLostError):
        runner.resume(rid)

    stored = store.get_run(rid)
    assert stored is not None
    assert stored.status is RunStatus.RUNNING
    assert stored.lease_owner == "takeover-owner"
    assert [s.state for s in runner.history(rid).steps] == ["a", "b"]


# ----- concurrency (AC-017) -------------------------------------------------------------


@pytest.mark.ac("AC-017")
def test_two_interleaved_resumes_give_one_winner_and_write_nothing_for_loser(
    store: Any, run_id: Callable[[], str]
) -> None:
    runner, rid = _pause_at_gate(store, run_id)
    winner: list[RunResult[Any]] = []
    after_winner: list[Any] = []

    fired: list[bool] = []

    def hook(row: RunRow) -> None:
        if fired:
            return
        fired.append(True)  # set before the nested resume, which re-enters this hook
        winner.append(runner.resume(rid, Approval(approved=True, note="winner")))
        after_winner.append(_snapshot(store, rid))

    runner._after_read_hook = hook
    try:
        with pytest.raises(RunBusyError):
            runner.resume(rid, Approval(approved=True, note="loser"))
    finally:
        runner._after_read_hook = None

    assert winner[0].status is RunStatus.COMPLETED
    assert _snapshot(store, rid) == after_winner[0]
    assert runner.get_run(rid).status is RunStatus.COMPLETED
    assert runner.history(rid).steps[2].input == {"approved": True, "note": "winner"}


@pytest.mark.ac("AC-017")
def test_claim_conflict_on_executor_resume_maps_to_busy(
    store: Any, run_id: Callable[[], str]
) -> None:
    calls: list[int] = []
    runner: Runner[Any] = Runner(_flaky_machine(calls), store)
    rid = run_id()
    assert runner.run(rid, Flow()).status is RunStatus.FAILED
    winner: list[RunResult[Any]] = []

    fired: list[bool] = []

    def hook(row: RunRow) -> None:
        if fired:
            return
        fired.append(True)  # set before the nested resume, which re-enters this hook
        winner.append(runner.resume(rid))

    runner._after_read_hook = hook
    try:
        with pytest.raises(RunBusyError):
            runner.resume(rid)
    finally:
        runner._after_read_hook = None

    assert winner[0].status is RunStatus.COMPLETED
    assert runner.get_run(rid).status is RunStatus.COMPLETED


# ----- routing at a wait state (DES-015, DES-017) ----------------------------------------


@pytest.mark.ac("AC-012")
def test_router_failure_at_wait_state_fails_run_and_needs_input_again(
    store: Any, run_id: Callable[[], str]
) -> None:
    runner: Runner[Any] = Runner(_router_machine(), store)
    rid = run_id()
    assert runner.run(rid, Flow()).status is RunStatus.WAITING
    steps_before = len(runner.history(rid).steps)
    transitions_before = len(runner.history(rid).transitions)

    failed = runner.resume(rid, Approval(approved=True, note="boom"))

    assert failed.status is RunStatus.FAILED
    assert failed.position == "gate"
    assert failed.error is not None
    assert failed.error.type == "RuntimeError"
    assert failed.error.message == "router boom"
    assert failed.context.log == ["prep"]
    assert failed.context.approved is False
    history = runner.history(rid)
    assert len(history.steps) == steps_before + 1
    assert len(history.transitions) == transitions_before
    record = history.steps[-1]
    assert record.kind is StepKind.RESUME
    assert record.state == "gate"
    assert record.input == {"approved": True, "note": "boom"}
    assert record.error is not None and record.error.message == "router boom"
    assert record.context is not None and record.context.approved is False
    info = runner.get_run(rid)
    assert info.status is RunStatus.FAILED
    assert info.position == "gate"
    assert info.step_count == 1

    before = _snapshot(store, rid)
    with pytest.raises(InvalidResumeInputError):
        runner.resume(rid)
    assert _snapshot(store, rid) == before

    done = runner.resume(rid, Approval(approved=True, note="ok"))
    assert done.status is RunStatus.COMPLETED
    assert done.context.log == ["prep", "finish"]


@pytest.mark.ac("AC-009")
def test_wait_followed_by_wait_writes_resume_and_wait_records_in_one_commit(
    store: Any, run_id: Callable[[], str]
) -> None:
    runner: Runner[Any] = Runner(_wait_chain_machine(), store)
    rid = run_id()
    assert runner.run(rid, Flow()).status is RunStatus.WAITING
    before = store.get_run(rid)
    assert before is not None

    result = runner.resume(rid, Approval(approved=True))

    assert result.status is RunStatus.WAITING
    assert result.position == "gate2"
    assert result.expects == context_class_name(Approval)
    after = store.get_run(rid)
    assert after is not None
    assert after.revision == before.revision + 1
    history = runner.history(rid)
    assert [(s.seq, s.kind, s.state) for s in history.steps] == [
        (1, StepKind.EXECUTOR, "prep"),
        (2, StepKind.WAIT, "gate1"),
        (3, StepKind.RESUME, "gate1"),
        (4, StepKind.WAIT, "gate2"),
    ]
    assert [(t.from_state, t.to_state, t.step_seq) for t in history.transitions][-1] == (
        "gate1",
        "gate2",
        3,
    )
    assert runner.get_run(rid).step_count == 1


@pytest.mark.ac("AC-006")
def test_terminal_wait_state_completes_on_resume(store: Any, run_id: Callable[[], str]) -> None:
    runner: Runner[Any] = Runner(_terminal_gate_machine(), store)
    rid = run_id()
    assert runner.run(rid, Flow()).status is RunStatus.WAITING

    result = runner.resume(rid, Approval(approved=True, note="fin"))

    assert result.status is RunStatus.COMPLETED
    assert result.position is None
    assert result.context.note == "fin"
    info = runner.get_run(rid)
    assert info.status is RunStatus.COMPLETED
    assert info.step_count == 1
    history = runner.history(rid)
    assert [s.kind for s in history.steps] == [
        StepKind.EXECUTOR,
        StepKind.WAIT,
        StepKind.RESUME,
    ]
    assert len(history.transitions) == 1
