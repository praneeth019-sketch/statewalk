"""Store-agnostic conformance checks. Every Store implementation must pass them.

Subclass ``StoreConformance`` in a test module; the inherited ``test_*`` methods use the
``store`` fixture (any Store) and the ``run_id`` factory from ``tests/conftest.py``.
"""

from __future__ import annotations

from collections.abc import Callable
from datetime import datetime, timezone

import pytest

from statewalk.errors import ConflictError, RunAlreadyExistsError, RunNotFoundError
from statewalk.records import (
    ChosenBy,
    NewStep,
    NewTransition,
    RunRow,
    RunStatus,
    RunUpdate,
    StepKind,
)
from statewalk.store import Store

NOW = datetime(2026, 1, 2, 3, 4, 5, tzinfo=timezone.utc)
LATER = datetime(2026, 1, 2, 3, 5, 0, tzinfo=timezone.utc)


def make_run(
    run_id: str, *, machine: str = "demo", status: RunStatus = RunStatus.RUNNING
) -> RunRow:
    return RunRow(
        run_id=run_id,
        machine_name=machine,
        machine_fingerprint="fp-1",
        context_class="demo.Ctx",
        context_version=1,
        context_schema_hash="hash-1",
        pydantic_version="2.0.0",
        status=status,
        position="start",
        context_json='{"n": 0}',
        step_count=0,
        revision=0,
        created_at=NOW,
        updated_at=NOW,
    )


def make_update(
    *,
    status: RunStatus = RunStatus.RUNNING,
    position: str | None = "start",
    step_count: int = 0,
    context_json: str = '{"n": 1}',
) -> RunUpdate:
    return RunUpdate(
        status=status,
        position=position,
        context_json=context_json,
        context_class="demo.Ctx",
        context_version=1,
        context_schema_hash="hash-1",
        pydantic_version="2.0.0",
        step_count=step_count,
        updated_at=LATER,
    )


def make_step(step_index: int, state: str) -> NewStep:
    return NewStep(
        step_index=step_index,
        kind=StepKind.EXECUTOR,
        state=state,
        started_at=NOW,
        ended_at=LATER,
        duration_s=1.0,
        input_json='{"x": 1}',
        context_json='{"n": 1}',
    )


def make_transition(step_index: int, from_state: str, to_state: str) -> NewTransition:
    return NewTransition(
        step_index=step_index,
        from_state=from_state,
        to_state=to_state,
        chosen_by=ChosenBy.STATIC,
        at=LATER,
    )


class StoreConformance:
    """Checks every Store must satisfy. Collected by subclassing in a test module."""

    def test_create_then_get_round_trip(self, store: Store, run_id: Callable[[], str]) -> None:
        rid = run_id()
        row = make_run(rid)
        store.create_run(row)
        assert store.get_run(rid) == row

    def test_get_unknown_run_returns_none(self, store: Store) -> None:
        assert store.get_run("missing-run") is None

    def test_duplicate_create_raises_and_keeps_first(
        self, store: Store, run_id: Callable[[], str]
    ) -> None:
        rid = run_id()
        store.create_run(make_run(rid))
        with pytest.raises(RunAlreadyExistsError):
            store.create_run(make_run(rid, machine="other"))
        assert store.get_run(rid) == make_run(rid)

    def test_commit_increments_revision(self, store: Store, run_id: Callable[[], str]) -> None:
        rid = run_id()
        store.create_run(make_run(rid))
        store.commit(rid, expected_revision=0, update=make_update(position="s1"))
        row = store.get_run(rid)
        assert row is not None
        assert row.revision == 1
        assert row.position == "s1"
        assert row.context_json == '{"n": 1}'
        assert row.created_at == NOW
        assert row.updated_at == LATER
        store.commit(rid, expected_revision=1, update=make_update(position="s2"))
        row = store.get_run(rid)
        assert row is not None
        assert row.revision == 2
        assert row.position == "s2"

    def test_commit_returns_row_after_commit(
        self, store: Store, run_id: Callable[[], str]
    ) -> None:
        rid = run_id()
        store.create_run(make_run(rid))
        returned = store.commit(
            rid,
            expected_revision=0,
            update=make_update(position="s1", step_count=1),
            steps=[make_step(0, "s1")],
            transitions=[make_transition(0, "start", "s1")],
        )
        assert isinstance(returned, RunRow)
        assert returned.run_id == rid
        assert returned.revision == 1
        assert returned.position == "s1"
        assert returned.step_count == 1
        assert returned.created_at == NOW
        assert returned.updated_at == LATER
        assert returned == store.get_run(rid)

    def test_commit_returned_row_is_detached(
        self, store: Store, run_id: Callable[[], str]
    ) -> None:
        rid = run_id()
        store.create_run(make_run(rid))
        returned = store.commit(rid, expected_revision=0, update=make_update(position="s1"))
        returned.position = "tampered"
        after = store.get_run(rid)
        assert after is not None
        assert after.position == "s1"

    def test_stale_revision_conflicts_and_writes_nothing(
        self, store: Store, run_id: Callable[[], str]
    ) -> None:
        rid = run_id()
        store.create_run(make_run(rid))
        committed = store.commit(
            rid,
            expected_revision=0,
            update=make_update(position="s1", step_count=1),
            steps=[make_step(0, "s1")],
            transitions=[make_transition(0, "start", "s1")],
        )
        before_history = store.get_history(rid)
        with pytest.raises(ConflictError):
            store.commit(
                rid,
                expected_revision=0,
                update=make_update(position="s2", step_count=2),
                steps=[make_step(0, "s2")],
                transitions=[make_transition(0, "s1", "s2")],
            )
        assert store.get_run(rid) == committed
        assert store.get_history(rid) == before_history

    def test_step_and_transition_seq_and_step_index_resolution(
        self, store: Store, run_id: Callable[[], str]
    ) -> None:
        rid = run_id()
        store.create_run(make_run(rid))
        store.commit(
            rid,
            expected_revision=0,
            update=make_update(position="b", step_count=2),
            steps=[make_step(0, "a"), make_step(1, "b")],
            transitions=[make_transition(1, "a", "b"), make_transition(0, "start", "a")],
        )
        steps, transitions = store.get_history(rid)
        assert [s.seq for s in steps] == [1, 2]
        assert [s.state for s in steps] == ["a", "b"]
        assert steps[0].kind == StepKind.EXECUTOR
        assert steps[0].input_json == '{"x": 1}'
        assert [t.seq for t in transitions] == [1, 2]
        assert [t.step_seq for t in transitions] == [2, 1]
        assert [(t.from_state, t.to_state) for t in transitions] == [
            ("a", "b"),
            ("start", "a"),
        ]

        store.commit(
            rid,
            expected_revision=1,
            update=make_update(position="c", step_count=3),
            steps=[make_step(0, "c")],
            transitions=[make_transition(0, "b", "c")],
        )
        steps, transitions = store.get_history(rid)
        assert [s.seq for s in steps] == [1, 2, 3]
        assert [t.seq for t in transitions] == [1, 2, 3]
        assert transitions[2].step_seq == 3
        assert transitions[2].run_id == rid

    def test_history_of_new_run_is_empty(self, store: Store, run_id: Callable[[], str]) -> None:
        rid = run_id()
        store.create_run(make_run(rid))
        assert store.get_history(rid) == ([], [])

    def test_invalid_step_index_writes_nothing(
        self, store: Store, run_id: Callable[[], str]
    ) -> None:
        rid = run_id()
        store.create_run(make_run(rid))
        with pytest.raises(ValueError):
            store.commit(
                rid,
                expected_revision=0,
                update=make_update(position="a"),
                steps=[make_step(0, "a")],
                transitions=[make_transition(3, "start", "a")],
            )
        row = store.get_run(rid)
        assert row is not None
        assert row.revision == 0
        assert row.position == "start"
        assert store.get_history(rid) == ([], [])

    def test_list_runs_filters_by_status_and_machine(
        self, store: Store, run_id: Callable[[], str]
    ) -> None:
        r1, r2, r3 = run_id(), run_id(), run_id()
        store.create_run(make_run(r1, machine="alpha"))
        store.create_run(make_run(r2, machine="beta"))
        store.create_run(make_run(r3, machine="alpha", status=RunStatus.COMPLETED))
        assert [r.run_id for r in store.list_runs()] == [r1, r2, r3]
        assert [r.run_id for r in store.list_runs(status=RunStatus.RUNNING)] == [r1, r2]
        assert [r.run_id for r in store.list_runs(status=RunStatus.COMPLETED)] == [r3]
        assert [r.run_id for r in store.list_runs(machine_name="alpha")] == [r1, r3]
        assert [r.run_id for r in store.list_runs(machine_name="beta")] == [r2]
        assert [
            r.run_id
            for r in store.list_runs(status=RunStatus.RUNNING, machine_name="alpha")
        ] == [r1]
        assert store.list_runs(machine_name="nope") == []

    def test_list_runs_filters_are_keyword_only(self, store: Store) -> None:
        with pytest.raises(TypeError):
            store.list_runs(RunStatus.RUNNING)  # type: ignore[call-arg, misc]

    def test_get_history_is_ordered_by_seq_across_commits(
        self, store: Store, run_id: Callable[[], str]
    ) -> None:
        rid = run_id()
        store.create_run(make_run(rid))
        for revision, state in enumerate(["a", "b", "c"]):
            store.commit(
                rid,
                expected_revision=revision,
                update=make_update(position=state),
                steps=[make_step(0, state), make_step(1, state)],
                transitions=[make_transition(1, state, state), make_transition(0, state, state)],
            )
        steps, transitions = store.get_history(rid)
        assert [s.seq for s in steps] == [1, 2, 3, 4, 5, 6]
        assert [t.seq for t in transitions] == [1, 2, 3, 4, 5, 6]
        assert [s.state for s in steps] == ["a", "a", "b", "b", "c", "c"]
        assert [t.step_seq for t in transitions] == [2, 1, 4, 3, 6, 5]

    def test_commit_unknown_run_raises_not_found(self, store: Store) -> None:
        with pytest.raises(RunNotFoundError):
            store.commit(
                "missing-run",
                expected_revision=0,
                update=make_update(),
                steps=[make_step(0, "a")],
                transitions=[make_transition(0, "start", "a")],
            )

    def test_get_history_unknown_run_raises_not_found(self, store: Store) -> None:
        with pytest.raises(RunNotFoundError):
            store.get_history("missing-run")

    def test_returned_rows_are_detached_copies(
        self, store: Store, run_id: Callable[[], str]
    ) -> None:
        rid = run_id()
        store.create_run(make_run(rid))
        store.commit(
            rid,
            expected_revision=0,
            update=make_update(position="s1"),
            steps=[make_step(0, "s1")],
        )
        row = store.get_run(rid)
        assert row is not None
        row.position = "tampered"
        after = store.get_run(rid)
        assert after is not None
        assert after.position == "s1"
        steps, _ = store.get_history(rid)
        steps.clear()
        assert len(store.get_history(rid)[0]) == 1
