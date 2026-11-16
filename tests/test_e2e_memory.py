"""End-to-end path through the public API only: define, run, pause, resume, history.

Every name used here is imported from ``statewalk`` itself, never from a submodule.
"""

from __future__ import annotations

import subprocess
import sys
from collections.abc import Sequence
from datetime import timedelta

import pytest
from pydantic import BaseModel

import statewalk
from statewalk import (
    ChosenBy,
    InMemoryStore,
    NewStep,
    NewTransition,
    Router,
    Runner,
    RunRow,
    RunStatus,
    RunUpdate,
    StateExecutor,
    StateMachine,
    StepKind,
    StepRow,
    Store,
    TransitionRow,
    WorkflowContext,
)


class Order(WorkflowContext):
    order_id: str
    loops: int = 0
    shipped: bool = False
    approved: bool = False
    reviewer: str = ""


class ApprovalInput(BaseModel):
    approved: bool
    reviewer: str


class Loop(StateExecutor[Order]):
    def execute(self, ctx: Order) -> Order:
        return ctx.model_copy(update={"loops": ctx.loops + 1})


class LoopRouter(Router[Order]):
    def route(self, ctx: Order) -> str:
        return "loop" if ctx.loops < 2 else "flaky"


class FlakyOnce(StateExecutor[Order]):
    """Fails on its first call only, so the first run fails and the resume succeeds."""

    def __init__(self) -> None:
        self.calls = 0

    def execute(self, ctx: Order) -> Order:
        self.calls += 1
        if self.calls == 1:
            raise RuntimeError("transient upstream failure")
        return ctx


class Ship(StateExecutor[Order]):
    def execute(self, ctx: Order) -> Order:
        return ctx.model_copy(update={"shipped": True})


class DelegatingStore(Store):
    """Custom store that wraps InMemoryStore by delegation and counts commits."""

    def __init__(self) -> None:
        self._inner = InMemoryStore()
        self.commits = 0

    def create_run(self, row: RunRow) -> None:
        self._inner.create_run(row)

    def get_run(self, run_id: str) -> RunRow | None:
        return self._inner.get_run(run_id)

    def commit(
        self,
        run_id: str,
        *,
        expected_revision: int,
        update: RunUpdate,
        steps: Sequence[NewStep] = (),
        transitions: Sequence[NewTransition] = (),
    ) -> RunRow:
        self.commits += 1
        return self._inner.commit(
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
        return self._inner.list_runs(status=status, machine_name=machine_name)

    def get_history(self, run_id: str) -> tuple[list[StepRow], list[TransitionRow]]:
        return self._inner.get_history(run_id)


def build_machine(flaky: FlakyOnce) -> StateMachine[Order]:
    machine: StateMachine[Order] = StateMachine("order", context_type=Order, start="loop")
    machine.add_state("loop", Loop(), next=("loop", "flaky"), router=LoopRouter())
    machine.add_state("flaky", flaky, next=("await_approval",))
    machine.add_wait("await_approval", input_type=ApprovalInput, next=("ship",))
    machine.add_state("ship", Ship())
    return machine


@pytest.fixture
def flaky() -> FlakyOnce:
    return FlakyOnce()


@pytest.fixture
def store() -> DelegatingStore:
    return DelegatingStore()


@pytest.fixture
def runner(flaky: FlakyOnce, store: DelegatingStore) -> Runner[Order]:
    return Runner(build_machine(flaky), store, lease_duration=timedelta(hours=1))


@pytest.mark.ac("AC-015")
def test_define_run_pause_resume_history_through_public_api(
    runner: Runner[Order], flaky: FlakyOnce
) -> None:
    # Run: loop twice, then the flaky executor fails on its first call.
    failed = runner.run("order-1", Order(order_id="A-1"))
    assert failed.status is RunStatus.FAILED
    assert failed.position == "flaky"
    assert failed.error is not None and failed.error.type == "RuntimeError"
    assert failed.context.loops == 2

    # Resume a failed executor: it runs again, succeeds and pauses at the wait state.
    waiting = runner.resume("order-1")
    assert waiting.status is RunStatus.WAITING
    assert waiting.position == "await_approval"
    assert waiting.expects == f"{ApprovalInput.__module__}.{ApprovalInput.__qualname__}"
    assert flaky.calls == 2

    # Typed resume with a valid input model instance continues with typed context.
    done = runner.resume("order-1", ApprovalInput(approved=True, reviewer="ada"))
    assert done.status is RunStatus.COMPLETED
    assert done.position is None
    assert isinstance(done.context, Order)
    assert done.context.shipped is True
    assert done.context.approved is True
    assert done.context.reviewer == "ada"
    assert done.context.loops == 2


@pytest.mark.ac("AC-003")
def test_history_steps_and_transitions_are_ordered_by_seq(runner: Runner[Order]) -> None:
    runner.run("order-2", Order(order_id="A-2"))
    runner.resume("order-2")
    runner.resume("order-2", ApprovalInput(approved=True, reviewer="ada"))

    history = runner.history("order-2")
    seqs = [step.seq for step in history.steps]
    assert seqs == sorted(seqs) and seqs == list(range(1, len(seqs) + 1))
    tseqs = [t.seq for t in history.transitions]
    assert tseqs == sorted(tseqs) and tseqs == list(range(1, len(tseqs) + 1))

    kinds = [(step.kind, step.state) for step in history.steps]
    assert kinds == [
        (StepKind.EXECUTOR, "loop"),
        (StepKind.EXECUTOR, "loop"),
        (StepKind.EXECUTOR, "flaky"),
        (StepKind.EXECUTOR, "flaky"),
        (StepKind.WAIT, "await_approval"),
        (StepKind.RESUME, "await_approval"),
        (StepKind.EXECUTOR, "ship"),
    ]


@pytest.mark.ac("AC-005")
def test_transitions_and_snapshots_are_recorded(runner: Runner[Order]) -> None:
    runner.run("order-3", Order(order_id="A-3"))
    runner.resume("order-3")
    runner.resume("order-3", ApprovalInput(approved=True, reviewer="ada"))

    history = runner.history("order-3")
    edges = [(t.from_state, t.to_state, t.chosen_by) for t in history.transitions]
    assert edges == [
        ("loop", "loop", ChosenBy.ROUTER),
        ("loop", "flaky", ChosenBy.ROUTER),
        ("flaky", "await_approval", ChosenBy.STATIC),
        ("await_approval", "ship", ChosenBy.STATIC),
    ]
    assert all(t.router in (None, "LoopRouter") for t in history.transitions)

    # Snapshots are typed Order instances when typed=True and carry the state after each step.
    loop_snapshots = [s.context.loops for s in history.steps if s.state == "loop"]
    assert loop_snapshots == [1, 2]
    assert all(isinstance(s.context, Order) for s in history.steps)
    untyped = runner.history("order-3", typed=False)
    assert isinstance(untyped.steps[0].context, dict)
    assert untyped.steps[0].context["loops"] == 1


@pytest.mark.ac("AC-012")
def test_failed_run_is_retried_by_resume(runner: Runner[Order], flaky: FlakyOnce) -> None:
    failed = runner.run("order-4", Order(order_id="A-4"))
    assert failed.status is RunStatus.FAILED
    info = runner.get_run("order-4")
    assert info.status is RunStatus.FAILED
    assert info.error is not None and info.error.message == "transient upstream failure"

    history = runner.history("order-4")
    failed_steps = [s for s in history.steps if s.error is not None]
    assert len(failed_steps) == 1 and failed_steps[0].state == "flaky"

    retried = runner.resume("order-4")
    assert retried.status is RunStatus.WAITING
    assert retried.error is None
    assert flaky.calls == 2


@pytest.mark.ac("AC-013")
def test_run_completes_and_is_not_resumable(runner: Runner[Order]) -> None:
    runner.run("order-5", Order(order_id="A-5"))
    runner.resume("order-5")
    done = runner.resume("order-5", ApprovalInput(approved=True, reviewer="ada"))
    assert done.status is RunStatus.COMPLETED
    assert runner.get_run("order-5").status is RunStatus.COMPLETED
    with pytest.raises(statewalk.RunNotResumableError):
        runner.resume("order-5", ApprovalInput(approved=True, reviewer="ada"))


@pytest.mark.ac("AC-014")
def test_custom_delegating_store_persists_the_whole_path(
    runner: Runner[Order], store: DelegatingStore
) -> None:
    runner.run("order-6", Order(order_id="A-6"))
    runner.resume("order-6")
    runner.resume("order-6", ApprovalInput(approved=True, reviewer="ada"))
    assert store.commits >= 6
    assert [row.run_id for row in store.list_runs()] == ["order-6"]
    steps, transitions = store.get_history("order-6")
    assert len(steps) == 7 and len(transitions) == 4


def test_public_all_has_no_private_names_and_every_name_imports() -> None:
    names = statewalk.__all__
    assert names, "__all__ must list the public API"
    assert not [name for name in names if name.startswith("_")]
    assert len(names) == len(set(names))
    for name in names:
        assert getattr(statewalk, name) is not None


def test_sqlite_store_is_exported_from_root() -> None:
    assert "SQLiteStore" in statewalk.__all__
    assert statewalk.SQLiteStore is statewalk.store.SQLiteStore


@pytest.mark.subprocess
def test_importing_statewalk_does_not_import_optional_dependencies() -> None:
    result = subprocess.run(
        [
            sys.executable,
            "-c",
            (
                "import statewalk, sys; "
                "assert not any(m in sys.modules for m in ('yaml','llmsession','litellm'))"
            ),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr
