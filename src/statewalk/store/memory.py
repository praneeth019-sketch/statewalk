"""Thread-safe in-memory store. Rows are deep-copied on the way in and out."""

from __future__ import annotations

import threading
from collections.abc import Sequence

from statewalk.errors import ConflictError, RunAlreadyExistsError, RunNotFoundError
from statewalk.records import (
    NewStep,
    NewTransition,
    RunRow,
    RunStatus,
    RunUpdate,
    StepRow,
    TransitionRow,
)
from statewalk.store.base import Store

__all__ = ["InMemoryStore"]


class InMemoryStore(Store):
    """Store that keeps every row in process memory behind a single lock."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._runs: dict[str, RunRow] = {}
        self._steps: dict[str, list[StepRow]] = {}
        self._transitions: dict[str, list[TransitionRow]] = {}

    def create_run(self, row: RunRow) -> None:
        with self._lock:
            if row.run_id in self._runs:
                raise RunAlreadyExistsError(row.run_id)
            self._runs[row.run_id] = row.model_copy(deep=True)
            self._steps[row.run_id] = []
            self._transitions[row.run_id] = []

    def get_run(self, run_id: str) -> RunRow | None:
        with self._lock:
            row = self._runs.get(run_id)
            return None if row is None else row.model_copy(deep=True)

    def commit(
        self,
        run_id: str,
        *,
        expected_revision: int,
        update: RunUpdate,
        steps: Sequence[NewStep] = (),
        transitions: Sequence[NewTransition] = (),
    ) -> RunRow:
        with self._lock:
            row = self._runs.get(run_id)
            if row is None:
                raise RunNotFoundError(run_id)
            if row.revision != expected_revision:
                raise ConflictError(
                    f"run {run_id!r}: expected revision {expected_revision}, "
                    f"stored revision is {row.revision}"
                )
            for transition in transitions:
                if not 0 <= transition.step_index < len(steps):
                    raise ValueError(
                        f"transition step_index {transition.step_index} does not index "
                        f"the {len(steps)} new step(s)"
                    )

            stored_steps = self._steps[run_id]
            stored_transitions = self._transitions[run_id]
            step_rows = [
                StepRow(
                    run_id=run_id,
                    seq=len(stored_steps) + offset + 1,
                    kind=step.kind,
                    state=step.state,
                    started_at=step.started_at,
                    ended_at=step.ended_at,
                    duration_s=step.duration_s,
                    error_json=step.error_json,
                    input_json=step.input_json,
                    context_json=step.context_json,
                )
                for offset, step in enumerate(steps)
            ]
            transition_rows = [
                TransitionRow(
                    run_id=run_id,
                    seq=len(stored_transitions) + offset + 1,
                    step_seq=step_rows[transition.step_index].seq,
                    from_state=transition.from_state,
                    to_state=transition.to_state,
                    chosen_by=transition.chosen_by,
                    router=transition.router,
                    at=transition.at,
                )
                for offset, transition in enumerate(transitions)
            ]

            new_row = row.model_copy(
                update={
                    "status": update.status,
                    "position": update.position,
                    "context_json": update.context_json,
                    "step_count": update.step_count,
                    "lease_owner": update.lease_owner,
                    "lease_expires_at": update.lease_expires_at,
                    "error_json": update.error_json,
                    "context_schema_hash": update.context_schema_hash,
                    "pydantic_version": update.pydantic_version,
                    "context_class": update.context_class,
                    "context_version": update.context_version,
                    "revision": expected_revision + 1,
                    "updated_at": update.updated_at,
                }
            )
            self._runs[run_id] = new_row
            stored_steps.extend(step_rows)
            stored_transitions.extend(transition_rows)
            return new_row.model_copy(deep=True)

    def list_runs(
        self,
        *,
        status: RunStatus | None = None,
        machine_name: str | None = None,
    ) -> list[RunRow]:
        with self._lock:
            return [
                row.model_copy(deep=True)
                for row in self._runs.values()
                if (status is None or row.status == status)
                and (machine_name is None or row.machine_name == machine_name)
            ]

    def get_history(self, run_id: str) -> tuple[list[StepRow], list[TransitionRow]]:
        with self._lock:
            if run_id not in self._runs:
                raise RunNotFoundError(run_id)
            steps = [step.model_copy(deep=True) for step in self._steps[run_id]]
            transitions = [t.model_copy(deep=True) for t in self._transitions[run_id]]
            return steps, transitions
