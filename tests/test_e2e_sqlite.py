"""End-to-end path through SQLiteStore: the memory scenario, reopening, and the conftest store.

Every name used here is imported from ``statewalk`` itself, never from a submodule.
"""

from __future__ import annotations

from collections.abc import Sequence
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import pytest
from pydantic import BaseModel

from statewalk import (
    InMemoryStore,
    NewStep,
    NewTransition,
    Router,
    Runner,
    RunResult,
    RunRow,
    RunStatus,
    RunUpdate,
    SQLiteStore,
    StateExecutor,
    StateMachine,
    StepRow,
    Store,
    TransitionRow,
    WorkflowContext,
)
from tests.conftest import FakeClock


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
    """Custom store that wraps another Store by delegation and counts commits."""

    def __init__(self, inner: Store) -> None:
        self._inner = inner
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


def _error_pair(error: Any) -> tuple[str, str] | None:
    return None if error is None else (error.type, error.message)


def run_scenario(store: Store, clock: FakeClock) -> dict[str, Any]:
    """Run the memory scenario and return a snapshot with timestamps and leases normalised.

    Timestamps, durations, lease owners and lease expiries are reduced to presence flags so
    that backends with different clocks and random lease tokens can be compared exactly.
    """
    runner = Runner(
        build_machine(FlakyOnce()), store, lease_duration=timedelta(hours=1), clock=clock
    )
    failed = runner.run("order-1", Order(order_id="A-1"))
    waiting = runner.resume("order-1")
    done = runner.resume("order-1", ApprovalInput(approved=True, reviewer="ada"))

    def normal_result(result: RunResult[Order]) -> dict[str, Any]:
        return {
            "run_id": result.run_id,
            "status": result.status.value,
            "position": result.position,
            "expects": result.expects,
            "error": _error_pair(result.error),
            "context": result.context.model_dump(mode="json"),
        }

    info = runner.get_run("order-1")
    history = runner.history("order-1", typed=False)
    return {
        "results": [normal_result(failed), normal_result(waiting), normal_result(done)],
        "info": {
            "status": info.status.value,
            "position": info.position,
            "expects": info.expects,
            "error": _error_pair(info.error),
            "step_count": info.step_count,
            "revision": info.revision,
            "fingerprint_matches": info.fingerprint_matches,
            "lease_held": info.lease_owner is not None,
            "lease_expiry_set": info.lease_expires_at is not None,
        },
        "listed": [(row.run_id, row.status.value) for row in runner.list_runs()],
        "steps": [
            {
                "seq": step.seq,
                "kind": step.kind.value,
                "state": step.state,
                "ended": step.ended_at is not None,
                "error": _error_pair(step.error),
                "input": step.input,
                "context": step.context,
            }
            for step in history.steps
        ],
        "transitions": [
            {
                "seq": t.seq,
                "from": t.from_state,
                "to": t.to_state,
                "chosen_by": t.chosen_by.value,
                "router": t.router,
            }
            for t in history.transitions
        ],
    }


@pytest.mark.ac("AC-014")
def test_sqlite_scenario_matches_in_memory_after_normalisation(
    tmp_path: Path, clock: FakeClock
) -> None:
    memory = run_scenario(InMemoryStore(), clock)
    sqlite = run_scenario(SQLiteStore(tmp_path / "e2e.db"), clock)

    assert sqlite == memory
    assert [r["status"] for r in memory["results"]] == ["failed", "waiting", "completed"]
    assert memory["results"][0]["error"] == ("RuntimeError", "transient upstream failure")
    assert [s["state"] for s in memory["steps"]] == [
        "loop",
        "loop",
        "flaky",
        "flaky",
        "await_approval",
        "await_approval",
        "ship",
    ]
    assert [(t["from"], t["to"]) for t in memory["transitions"]] == [
        ("loop", "loop"),
        ("loop", "flaky"),
        ("flaky", "await_approval"),
        ("await_approval", "ship"),
    ]


@pytest.mark.ac("AC-014")
@pytest.mark.parametrize("inner", ["memory", "sqlite"])
def test_custom_store_subclass_runs_the_scenario_unchanged(
    inner: str, tmp_path: Path, clock: FakeClock
) -> None:
    baseline = run_scenario(InMemoryStore(), clock)
    backend: Store = InMemoryStore() if inner == "memory" else SQLiteStore(tmp_path / "d.db")
    delegating = DelegatingStore(backend)

    assert run_scenario(delegating, clock) == baseline
    assert delegating.commits >= 6


@pytest.mark.ac("AC-009")
def test_run_survives_reopening_the_database(tmp_path: Path, clock: FakeClock) -> None:
    path = tmp_path / "durable.db"
    flaky = FlakyOnce()
    first = Runner(
        build_machine(flaky), SQLiteStore(path), lease_duration=timedelta(hours=1), clock=clock
    )
    failed = first.run("order-d", Order(order_id="D-1"))
    assert failed.status is RunStatus.FAILED

    # Simulated process restart: a brand-new store and runner on the same file.
    second = Runner(
        build_machine(flaky), SQLiteStore(path), lease_duration=timedelta(hours=1), clock=clock
    )
    info = second.get_run("order-d")
    assert info.status is RunStatus.FAILED
    assert info.fingerprint_matches is True
    assert info.error is not None and info.error.message == "transient upstream failure"

    waiting = second.resume("order-d")
    assert waiting.status is RunStatus.WAITING
    assert waiting.expects == f"{ApprovalInput.__module__}.{ApprovalInput.__qualname__}"

    done = second.resume("order-d", ApprovalInput(approved=True, reviewer="ada"))
    assert done.status is RunStatus.COMPLETED
    assert isinstance(done.context, Order)
    assert done.context.shipped is True and done.context.loops == 2

    history = second.history("order-d")
    assert len(history.steps) == 7 and len(history.transitions) == 4
    assert [s.seq for s in history.steps] == list(range(1, 8))


@pytest.mark.ac("AC-009")
def test_store_fixture_sqlite_param_is_a_real_store(
    store: Any, request: pytest.FixtureRequest
) -> None:
    """Guards the conftest ``store`` fixture: the sqlite param must reach this body, not skip.

    The fixture skips only on ImportError, and this module imports SQLiteStore at load time,
    so a missing or broken backend fails collection instead of silently skipping.
    """
    params = request.node.callspec.params
    backend = params.get("store")
    assert backend in ("memory", "sqlite")
    if backend == "sqlite":
        assert isinstance(store, SQLiteStore)
    else:
        assert isinstance(store, InMemoryStore)

    moment = datetime(2026, 1, 2, 3, 4, 5, tzinfo=timezone.utc)
    row = RunRow(
        run_id="guard-1",
        machine_name="guard",
        machine_fingerprint="fp",
        context_class="Guard",
        context_version=1,
        context_schema_hash="hash",
        pydantic_version="2",
        status=RunStatus.RUNNING,
        position="a",
        context_json="{}",
        step_count=0,
        revision=0,
        lease_owner="owner",
        lease_expires_at=moment + timedelta(hours=1),
        created_at=moment,
        updated_at=moment,
    )
    store.create_run(row)
    loaded = store.get_run("guard-1")
    assert loaded is not None
    assert loaded.context_json == "{}" and loaded.revision == 0
    assert loaded.lease_expires_at == moment + timedelta(hours=1)
