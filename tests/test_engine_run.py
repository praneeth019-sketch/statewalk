"""Runner: run, the drive loop, failure capture, step cap, inspection and logging."""

from __future__ import annotations

import logging
from collections.abc import Callable, Sequence
from datetime import timedelta
from typing import Any

import pydantic
import pytest
from pydantic import BaseModel, Field

from statewalk.context import WorkflowContext, context_class_name
from statewalk.engine import Runner
from statewalk.errors import (
    InvalidMachineError,
    InvalidRunIdError,
    LeaseLostError,
    RunAlreadyExistsError,
    RunNotFoundError,
    StoreError,
)
from statewalk.interfaces import Router, StateExecutor
from statewalk.machine import StateMachine
from statewalk.records import (
    ChosenBy,
    NewStep,
    NewTransition,
    RunRow,
    RunStatus,
    RunUpdate,
    StepKind,
    StepRow,
    TransitionRow,
)
from statewalk.store.base import Store


class Ctx(WorkflowContext):
    log: list[str] = Field(default_factory=list)
    count: int = 0
    label: str = ""


class Items(WorkflowContext):
    items: list[int] = Field(default_factory=list)


class Payload(WorkflowContext):
    payload: Any = None


class Reply(BaseModel):
    label: str


class Fn(StateExecutor[Any]):
    """Wrap a plain function as a StateExecutor."""

    def __init__(self, fn: Callable[[Any], Any]) -> None:
        self._fn = fn

    def execute(self, ctx: Any) -> Any:
        return self._fn(ctx)


class FnRouter(Router[Any]):
    def __init__(self, fn: Callable[[Any], str]) -> None:
        self._fn = fn

    def route(self, ctx: Any) -> str:
        return self._fn(ctx)


class BadRouter(Router[Any]):
    def route(self, ctx: Any) -> str:
        return "nowhere"


def _append(name: str) -> Fn:
    return Fn(lambda ctx: ctx.model_copy(update={"log": [*ctx.log, name]}))


def _three_state_machine(name: str = "three") -> StateMachine[Ctx]:
    machine: StateMachine[Ctx] = StateMachine(name, context_type=Ctx, start="a")
    machine.add_state("a", _append("a"), next=["b"])
    machine.add_state("b", _append("b"), next=["c"])
    machine.add_state("c", _append("c"))
    machine.validate()
    return machine


class DelegatingStore(Store):
    """Wraps any Store (memory or SQLite) and delegates all five public methods to it."""

    def __init__(self, inner: Store) -> None:
        self.inner = inner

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
        steps: Sequence[NewStep] = (),
        transitions: Sequence[NewTransition] = (),
    ) -> RunRow:
        return self.inner.commit(
            run_id,
            expected_revision=expected_revision,
            update=update,
            steps=steps,
            transitions=transitions,
        )

    def list_runs(
        self,
        *,
        status: RunStatus | None = None,
        machine_name: str | None = None,
    ) -> list[RunRow]:
        return self.inner.list_runs(status=status, machine_name=machine_name)

    def get_history(self, run_id: str) -> tuple[list[StepRow], list[TransitionRow]]:
        return self.inner.get_history(run_id)


class RecordingStore(DelegatingStore):
    """Wrapper that remembers every RunUpdate it commits."""

    def __init__(self, inner: Store) -> None:
        super().__init__(inner)
        self.updates: list[RunUpdate] = []

    def commit(
        self,
        run_id: str,
        *,
        expected_revision: int,
        update: RunUpdate,
        steps: Sequence[NewStep] = (),
        transitions: Sequence[NewTransition] = (),
    ) -> RunRow:
        self.updates.append(update)
        return super().commit(
            run_id,
            expected_revision=expected_revision,
            update=update,
            steps=steps,
            transitions=transitions,
        )


# ----- construction --------------------------------------------------------------------


@pytest.mark.ac("AC-004")
def test_invalid_machine_raises_without_touching_store(store: Any) -> None:
    machine: StateMachine[Ctx] = StateMachine("bad", context_type=Ctx, start="missing")
    seen: list[str] = []
    real_commit = store.commit

    def spy(*args: Any, **kwargs: Any) -> Any:
        seen.append("commit")
        return real_commit(*args, **kwargs)

    store.commit = spy  # type: ignore[method-assign]
    with pytest.raises(InvalidMachineError):
        Runner(machine, store)
    assert seen == []
    assert store.list_runs() == []


def test_non_positive_lease_duration_rejected(store: Any) -> None:
    with pytest.raises(ValueError):
        Runner(_three_state_machine(), store, lease_duration=timedelta(0))


def test_after_read_hook_is_initialised_to_none(store: Any) -> None:
    assert Runner(_three_state_machine(), store)._after_read_hook is None


# ----- run id, context type and duplicates ----------------------------------------------


@pytest.mark.parametrize(
    "bad_id",
    ["", "a" * 129, 'quo"te', "../etc", "a/b", "-leading", "a\nb", "sp ace", "back\\slash"],
)
def test_invalid_run_id_rejected_before_store(store: Any, bad_id: str) -> None:
    runner = Runner(_three_state_machine(), store)
    with pytest.raises(InvalidRunIdError):
        runner.run(bad_id, Ctx())
    assert store.list_runs() == []


@pytest.mark.parametrize("good_id", ["a", "run-0001", "x" * 128, "a.b_c:d-e"])
def test_valid_run_id_accepted(store: Any, good_id: str) -> None:
    result = Runner(_three_state_machine(), store).run(good_id, Ctx())
    assert result.run_id == good_id


def test_wrong_context_type_rejected(store: Any) -> None:
    runner = Runner(_three_state_machine(), store)
    with pytest.raises(TypeError):
        runner.run("run-1", Items())  # type: ignore[arg-type]
    assert store.list_runs() == []


def test_duplicate_run_id_raises(store: Any, run_id: Callable[[], str]) -> None:
    runner = Runner(_three_state_machine(), store)
    rid = run_id()
    runner.run(rid, Ctx())
    with pytest.raises(RunAlreadyExistsError):
        runner.run(rid, Ctx())


# ----- drive loop: completion, routing and branching ------------------------------------


@pytest.mark.ac("AC-005")
def test_three_state_run_completes_in_order(store: Any, run_id: Callable[[], str]) -> None:
    runner = Runner(_three_state_machine(), store)
    rid = run_id()
    result = runner.run(rid, Ctx())

    assert result.status is RunStatus.COMPLETED
    assert result.context.log == ["a", "b", "c"]
    assert result.error is None
    assert result.expects is None

    info = runner.get_run(rid)
    assert info.status is RunStatus.COMPLETED
    assert info.step_count == 3
    assert info.lease_owner is None
    assert info.lease_expires_at is None

    history = runner.history(rid)
    assert [s.state for s in history.steps] == ["a", "b", "c"]
    assert all(s.kind is StepKind.EXECUTOR for s in history.steps)
    assert [(t.from_state, t.to_state) for t in history.transitions] == [("a", "b"), ("b", "c")]
    assert all(t.chosen_by is ChosenBy.STATIC for t in history.transitions)


@pytest.mark.ac("AC-003")
@pytest.mark.ac("AC-015")
def test_router_loop_records_every_visit_and_hop(store: Any, run_id: Callable[[], str]) -> None:
    def work(ctx: Ctx) -> Ctx:
        return ctx.model_copy(update={"count": ctx.count + 1, "log": [*ctx.log, "work"]})

    machine: StateMachine[Ctx] = StateMachine("loop", context_type=Ctx, start="start")
    machine.add_state("start", _append("start"), next=["work"])
    machine.add_state(
        "work",
        Fn(work),
        next=["work", "done"],
        router=FnRouter(lambda ctx: "work" if ctx.count < 3 else "done"),
    )
    machine.add_state("done", _append("done"))
    runner = Runner(machine, store)
    rid = run_id()

    result = runner.run(rid, Ctx())

    assert result.status is RunStatus.COMPLETED
    assert result.context.count == 3
    assert result.context.log == ["start", "work", "work", "work", "done"]
    history = runner.history(rid)
    assert [s.state for s in history.steps] == ["start", "work", "work", "work", "done"]
    assert [s.seq for s in history.steps] == [1, 2, 3, 4, 5]
    hops = [(t.from_state, t.to_state, t.chosen_by) for t in history.transitions]
    assert hops == [
        ("start", "work", ChosenBy.STATIC),
        ("work", "work", ChosenBy.ROUTER),
        ("work", "work", ChosenBy.ROUTER),
        ("work", "done", ChosenBy.ROUTER),
    ]
    assert [t.step_seq for t in history.transitions] == [1, 2, 3, 4]
    assert all(t.router == "FnRouter" for t in history.transitions[1:])
    assert runner.get_run(rid).step_count == 5


@pytest.mark.ac("AC-003")
def test_router_branches_to_declared_target(store: Any, run_id: Callable[[], str]) -> None:
    machine: StateMachine[Ctx] = StateMachine("branch", context_type=Ctx, start="decide")
    machine.add_state(
        "decide",
        _append("decide"),
        next=["left", "right"],
        router=FnRouter(lambda ctx: "left" if ctx.count == 0 else "right"),
    )
    machine.add_state("left", _append("left"))
    machine.add_state("right", _append("right"))
    runner = Runner(machine, store)
    rid = run_id()

    result = runner.run(rid, Ctx(count=0))

    assert result.status is RunStatus.COMPLETED
    assert result.context.log == ["decide", "left"]


@pytest.mark.ac("AC-004")
def test_undeclared_router_target_fails_naming_router_and_target(
    store: Any, run_id: Callable[[], str]
) -> None:
    machine: StateMachine[Ctx] = StateMachine("bad-route", context_type=Ctx, start="a")
    machine.add_state("a", _append("a"), next=["decide"])
    machine.add_state("decide", _append("decide"), next=["left", "right"], router=BadRouter())
    machine.add_state("left", _append("left"))
    machine.add_state("right", _append("right"))
    runner = Runner(machine, store)
    rid = run_id()

    result = runner.run(rid, Ctx())

    assert result.status is RunStatus.FAILED
    assert result.error is not None
    assert "BadRouter" in result.error.message
    assert "nowhere" in result.error.message
    assert result.position == "decide"
    assert result.context.log == ["a"]
    assert runner.get_run(rid).status is RunStatus.FAILED


# ----- failure capture ------------------------------------------------------------------


@pytest.mark.ac("AC-012")
def test_executor_exception_returns_failed_result_with_last_good_context(
    store: Any, run_id: Callable[[], str]
) -> None:
    def boom(ctx: Ctx) -> Ctx:
        raise RuntimeError("boom")

    machine: StateMachine[Ctx] = StateMachine("fail", context_type=Ctx, start="a")
    machine.add_state("a", _append("a"), next=["b"])
    machine.add_state("b", Fn(boom))
    runner = Runner(machine, store)
    rid = run_id()

    result = runner.run(rid, Ctx())

    assert result.status is RunStatus.FAILED
    assert result.position == "b"
    assert result.error is not None
    assert result.error.type == "RuntimeError"
    assert result.error.message == "boom"
    assert result.error.traceback is not None
    assert result.context.log == ["a"]

    info = runner.get_run(rid)
    assert info.status is RunStatus.FAILED
    assert info.position == "b"
    assert info.error is not None and info.error.type == "RuntimeError"
    assert info.lease_owner is None
    assert info.lease_expires_at is None
    assert info.step_count == 2

    history = runner.history(rid)
    failed = history.steps[-1]
    assert failed.state == "b"
    assert failed.error is not None and failed.error.message == "boom"
    assert failed.ended_at is not None and failed.duration_s is not None
    assert failed.context is not None
    assert failed.context.log == ["a"]
    assert history.steps[0].error is None


def test_mutation_before_exception_leaves_committed_context_intact(
    store: Any, run_id: Callable[[], str]
) -> None:
    def mutate_then_fail(ctx: Items) -> Items:
        ctx.items.append(99)
        raise RuntimeError("after mutation")

    machine: StateMachine[Items] = StateMachine("mutate", context_type=Items, start="m")
    machine.add_state("m", Fn(mutate_then_fail))
    runner = Runner(machine, store)
    rid = run_id()
    original = Items(items=[1, 2])

    result = runner.run(rid, original)

    assert result.status is RunStatus.FAILED
    assert result.context.items == [1, 2]
    assert original.items == [1, 2]
    history = runner.history(rid)
    assert history.steps[-1].context is not None
    assert history.steps[-1].context.items == [1, 2]


@pytest.mark.parametrize(
    "executor",
    [
        pytest.param(lambda ctx: {"count": 1}, id="wrong-type-dict"),
        pytest.param(lambda ctx: None, id="none"),
        pytest.param(lambda ctx: Items(), id="wrong-context-class"),
    ],
)
def test_wrong_return_type_is_state_failure(
    store: Any, run_id: Callable[[], str], executor: Callable[[Any], Any]
) -> None:
    machine: StateMachine[Ctx] = StateMachine("types", context_type=Ctx, start="a")
    machine.add_state("a", Fn(executor))
    runner = Runner(machine, store)
    rid = run_id()

    result = runner.run(rid, Ctx())

    assert result.status is RunStatus.FAILED
    assert result.error is not None and result.error.type == "TypeError"
    assert result.context == Ctx()


def test_serialization_failure_is_state_failure(store: Any, run_id: Callable[[], str]) -> None:
    machine: StateMachine[Payload] = StateMachine("ser", context_type=Payload, start="a")
    machine.add_state("a", Fn(lambda ctx: Payload(payload=object())))
    runner = Runner(machine, store)
    rid = run_id()

    result = runner.run(rid, Payload())

    assert result.status is RunStatus.FAILED
    assert result.error is not None
    assert result.error.type == "PydanticSerializationError"
    assert result.context == Payload()


# ----- step cap -------------------------------------------------------------------------


@pytest.mark.ac("AC-013")
def test_step_cap_fails_with_refused_state_record_and_no_increment(
    store: Any, run_id: Callable[[], str]
) -> None:
    machine: StateMachine[Ctx] = StateMachine("capped", context_type=Ctx, start="a", max_steps=2)
    machine.add_state("a", _append("a"), next=["b"])
    machine.add_state("b", _append("b"), next=["c"])
    machine.add_state("c", _append("c"))
    runner = Runner(machine, store)
    rid = run_id()

    result = runner.run(rid, Ctx())

    assert result.status is RunStatus.FAILED
    assert result.error is not None
    assert result.error.type == "MaxStepsExceeded"
    assert result.position == "c"
    assert result.context.log == ["a", "b"]

    info = runner.get_run(rid)
    assert info.step_count == 2
    assert info.status is RunStatus.FAILED

    history = runner.history(rid)
    assert [s.state for s in history.steps] == ["a", "b", "c"]
    refused = history.steps[-1]
    assert refused.kind is StepKind.EXECUTOR
    assert refused.error is not None and refused.error.type == "MaxStepsExceeded"
    assert refused.started_at == refused.ended_at


# ----- lease and store failure handling -------------------------------------------------


class BumpBeforeCommit(DelegatingStore):
    """Bumps the revision behind the runner's back before one chosen commit."""

    def __init__(self, inner: Store, bump_at: int) -> None:
        super().__init__(inner)
        self._bump_at = bump_at
        self._calls = 0

    def commit(
        self,
        run_id: str,
        *,
        expected_revision: int,
        update: RunUpdate,
        steps: Sequence[NewStep] = (),
        transitions: Sequence[NewTransition] = (),
    ) -> RunRow:
        self._calls += 1
        if self._calls == self._bump_at:
            row = self.inner.get_run(run_id)
            assert row is not None
            update = RunUpdate(
                status=row.status,
                position=row.position,
                context_json=row.context_json,
                step_count=row.step_count,
                lease_owner="other-owner",
                lease_expires_at=row.lease_expires_at,
                error_json=row.error_json,
                context_schema_hash=row.context_schema_hash,
                pydantic_version=row.pydantic_version,
                context_class=row.context_class,
                context_version=row.context_version,
                updated_at=row.updated_at,
            )
            self.inner.commit(run_id, expected_revision=row.revision, update=update)
        return super().commit(
            run_id,
            expected_revision=expected_revision,
            update=update,
            steps=steps,
            transitions=transitions,
        )


def test_lease_lost_when_commit_hits_stale_revision(store: Any, run_id: Callable[[], str]) -> None:
    runner = Runner(_three_state_machine(), BumpBeforeCommit(store, bump_at=2))
    rid = run_id()

    with pytest.raises(LeaseLostError):
        runner.run(rid, Ctx())

    row = store.get_run(rid)
    assert row is not None
    assert row.lease_owner == "other-owner"
    assert row.position == "b"
    assert row.step_count == 1


def test_keyboard_interrupt_clears_lease_and_reraises(
    store: Any, run_id: Callable[[], str]
) -> None:
    def interrupt(ctx: Ctx) -> Ctx:
        raise KeyboardInterrupt

    machine: StateMachine[Ctx] = StateMachine("interrupt", context_type=Ctx, start="a")
    machine.add_state("a", _append("a"), next=["b"])
    machine.add_state("b", Fn(interrupt))
    runner = Runner(machine, store)
    rid = run_id()

    with pytest.raises(KeyboardInterrupt):
        runner.run(rid, Ctx())

    info = runner.get_run(rid)
    assert info.status is RunStatus.RUNNING
    assert info.position == "b"
    assert info.lease_owner is None
    assert info.lease_expires_at is None
    assert info.step_count == 1


class FailOnFailedCommit(DelegatingStore):
    def commit(
        self,
        run_id: str,
        *,
        expected_revision: int,
        update: RunUpdate,
        steps: Sequence[NewStep] = (),
        transitions: Sequence[NewTransition] = (),
    ) -> RunRow:
        if update.status is RunStatus.FAILED:
            raise StoreError("disk unavailable")
        return super().commit(
            run_id,
            expected_revision=expected_revision,
            update=update,
            steps=steps,
            transitions=transitions,
        )


def test_store_error_in_fail_commit_leaves_run_running(store: Any, run_id: Callable[[], str]) -> None:
    def boom(ctx: Ctx) -> Ctx:
        raise RuntimeError("state error")

    machine: StateMachine[Ctx] = StateMachine("fail-commit", context_type=Ctx, start="a")
    machine.add_state("a", Fn(boom))
    runner = Runner(machine, FailOnFailedCommit(store))
    rid = run_id()

    with pytest.raises(StoreError):
        runner.run(rid, Ctx())

    row = store.get_run(rid)
    assert row is not None
    assert row.status is RunStatus.RUNNING


class FailOnSecondCommit(DelegatingStore):
    def __init__(self, inner: Store) -> None:
        super().__init__(inner)
        self._calls = 0

    def commit(
        self,
        run_id: str,
        *,
        expected_revision: int,
        update: RunUpdate,
        steps: Sequence[NewStep] = (),
        transitions: Sequence[NewTransition] = (),
    ) -> RunRow:
        self._calls += 1
        if self._calls == 2:
            raise StoreError("connection reset")
        return super().commit(
            run_id,
            expected_revision=expected_revision,
            update=update,
            steps=steps,
            transitions=transitions,
        )


def test_store_error_in_drive_commit_propagates_without_release(
    store: Any, run_id: Callable[[], str]
) -> None:
    runner = Runner(_three_state_machine(), FailOnSecondCommit(store))
    rid = run_id()

    with pytest.raises(StoreError):
        runner.run(rid, Ctx())

    row = store.get_run(rid)
    assert row is not None
    assert row.status is RunStatus.RUNNING
    assert row.lease_owner is not None
    assert row.lease_expires_at is not None


# ----- waiting --------------------------------------------------------------------------


def test_run_pauses_at_wait_state_and_reports_expected_input(
    store: Any, run_id: Callable[[], str]
) -> None:
    machine: StateMachine[Ctx] = StateMachine("waiting", context_type=Ctx, start="a")
    machine.add_state("a", _append("a"), next=["reply"])
    machine.add_wait("reply", input_type=Reply, next=["c"])
    machine.add_state("c", _append("c"))
    runner = Runner(machine, store)
    rid = run_id()

    result = runner.run(rid, Ctx())

    assert result.status is RunStatus.WAITING
    assert result.position == "reply"
    assert result.expects == context_class_name(Reply)
    assert result.context.log == ["a"]

    info = runner.get_run(rid)
    assert info.status is RunStatus.WAITING
    assert info.expects == context_class_name(Reply)
    assert info.lease_owner is None
    assert info.lease_expires_at is None
    assert info.step_count == 1

    history = runner.history(rid)
    assert [s.kind for s in history.steps] == [StepKind.EXECUTOR, StepKind.WAIT]
    wait = history.steps[1]
    assert wait.state == "reply"
    assert wait.started_at == wait.ended_at
    assert wait.duration_s == 0
    assert wait.context is not None and wait.context.log == ["a"]
    assert [(t.from_state, t.to_state) for t in history.transitions] == [("a", "reply")]


# ----- inspection -----------------------------------------------------------------------


@pytest.mark.ac("AC-009")
def test_get_run_reports_every_field(store: Any, run_id: Callable[[], str]) -> None:
    machine = _three_state_machine("inspect")
    runner = Runner(machine, store)
    rid = run_id()
    runner.run(rid, Ctx())

    info = runner.get_run(rid)

    assert info.run_id == rid
    assert info.status is RunStatus.COMPLETED
    assert info.position is None
    assert info.expects is None
    assert info.error is None
    assert info.step_count == 3
    assert info.lease_owner is None
    assert info.lease_expires_at is None
    assert info.fingerprint_matches is True
    assert info.revision == 3


@pytest.mark.ac("AC-009")
def test_fingerprint_matches_turns_false_after_definition_change(store: Any) -> None:
    rid = "drift-1"
    Runner(_three_state_machine("drift"), store).run(rid, Ctx())

    changed: StateMachine[Ctx] = StateMachine("drift", context_type=Ctx, start="a")
    changed.add_state("a", _append("a"), next=["b"])
    changed.add_state("b", _append("b"), next=["c"])
    changed.add_state("c", _append("c"), next=["d"])
    changed.add_state("d", _append("d"))
    changed_runner = Runner(changed, store)

    assert changed_runner.get_run(rid).fingerprint_matches is False


def test_get_run_unknown_id_raises(store: Any) -> None:
    with pytest.raises(RunNotFoundError):
        Runner(_three_state_machine(), store).get_run("missing")


def test_list_runs_filters_by_status_and_machine(store: Any) -> None:
    first = Runner(_three_state_machine("mine"), store)
    other = Runner(_three_state_machine("other"), store)
    failing_machine: StateMachine[Ctx] = StateMachine("mine", context_type=Ctx, start="a")
    failing_machine.add_state("a", Fn(lambda ctx: 1 / 0))
    failing = Runner(failing_machine, store)

    first.run("done-1", Ctx())
    failing.run("failed-1", Ctx())
    other.run("other-1", Ctx())

    all_mine = {info.run_id for info in first.list_runs()}
    assert all_mine == {"done-1", "failed-1"}
    assert {info.run_id for info in first.list_runs(RunStatus.COMPLETED)} == {"done-1"}
    assert {info.run_id for info in first.list_runs(status=RunStatus.FAILED)} == {"failed-1"}
    assert first.list_runs(status=RunStatus.WAITING) == []


def test_history_untyped_returns_plain_dicts(store: Any, run_id: Callable[[], str]) -> None:
    runner = Runner(_three_state_machine(), store)
    rid = run_id()
    runner.run(rid, Ctx())

    history = runner.history(rid, typed=False)

    assert isinstance(history.steps[0].context, dict)
    assert history.steps[-1].context["log"] == ["a", "b", "c"]
    assert [s.seq for s in history.steps] == [1, 2, 3]


def test_history_typed_returns_context_instances(store: Any, run_id: Callable[[], str]) -> None:
    runner = Runner(_three_state_machine(), store)
    rid = run_id()
    runner.run(rid, Ctx())

    history = runner.history(rid)

    assert all(isinstance(s.context, Ctx) for s in history.steps)
    assert history.steps[0].context == Ctx(log=["a"])
    assert history.steps[0].duration_s is not None and history.steps[0].duration_s >= 0
    assert history.steps[0].started_at <= history.steps[0].ended_at  # type: ignore[operator]
    assert history.steps[0].error is None


def test_history_unknown_run_raises(store: Any) -> None:
    with pytest.raises(RunNotFoundError):
        Runner(_three_state_machine(), store).history("missing")


# ----- stamps on every update -----------------------------------------------------------


def test_every_update_carries_schema_hash_and_pydantic_version(
    store: Any, run_id: Callable[[], str]
) -> None:
    machine = _three_state_machine()
    recorder = RecordingStore(store)
    rid = run_id()
    Runner(machine, recorder).run(rid, Ctx())

    assert len(recorder.updates) == 3
    for update in recorder.updates:
        assert update.context_schema_hash == machine.schema_hash
        assert update.pydantic_version == pydantic.VERSION
        assert update.context_class == context_class_name(Ctx)
        assert update.context_version == Ctx.schema_version


# ----- logging --------------------------------------------------------------------------


def test_log_records_never_contain_context_values(
    caplog: pytest.LogCaptureFixture, store: Any, run_id: Callable[[], str]
) -> None:
    secret = "SECRET-VALUE-4242"

    def tag(ctx: Ctx) -> Ctx:
        return ctx.model_copy(update={"label": secret})

    def fail_later(ctx: Ctx) -> Ctx:
        raise RuntimeError("late failure")

    machine: StateMachine[Ctx] = StateMachine("logs", context_type=Ctx, start="a")
    machine.add_state("a", Fn(tag), next=["b"])
    machine.add_state("b", Fn(fail_later))
    runner = Runner(machine, store)
    rid = run_id()

    with caplog.at_level(logging.INFO, logger="statewalk"):
        runner.run(rid, Ctx(label=secret))

    records = [r for r in caplog.records if r.name == "statewalk"]
    assert records
    assert any(rid in r.getMessage() for r in records)
    assert any(r.levelno == logging.ERROR for r in records)
    for record in records:
        assert secret not in record.getMessage()
        assert secret not in str(record.args)
        assert record.__dict__.get("context") is None
