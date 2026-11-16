"""Abstract store contract.

A store persists run rows, step rows and transition rows. Writes are atomic
compare-and-set operations: ``commit`` applies every change in one indivisible step
or none of them. A commit is accepted only when ``expected_revision`` equals the
stored revision; the stored revision then increments by one. A stale revision raises
``ConflictError`` and leaves the run, its steps and its transitions unchanged.

Sequence numbers are 1-based and scoped to a run. Steps and transitions are only ever
appended, so ``get_history`` returns them in ascending ``seq`` order. Rows returned by a
store are detached copies: mutating them never changes stored state.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Sequence

from statewalk.records import (
    NewStep,
    NewTransition,
    RunRow,
    RunStatus,
    RunUpdate,
    StepRow,
    TransitionRow,
)

__all__ = ["Store"]


class Store(ABC):
    """Persistence contract used by the engine. Implementations must be thread-safe."""

    @abstractmethod
    def create_run(self, row: RunRow) -> None:
        """Insert a new run row, storing ``row`` exactly as given.

        Raises ``RunAlreadyExistsError`` if a run with ``row.run_id`` already exists.
        """

    @abstractmethod
    def get_run(self, run_id: str) -> RunRow | None:
        """Return a copy of the run row, or ``None`` if no such run exists."""

    @abstractmethod
    def commit(
        self,
        run_id: str,
        *,
        expected_revision: int,
        update: RunUpdate,
        steps: Sequence[NewStep] = (),
        transitions: Sequence[NewTransition] = (),
    ) -> RunRow:
        """Atomically apply a compare-and-set write to one run.

        Checks, in order: the run exists (else ``RunNotFoundError``); the stored revision
        equals ``expected_revision`` (else ``ConflictError``); every
        ``NewTransition.step_index`` indexes ``steps`` (else ``ValueError``). Only when
        all checks pass does it replace the mutable run fields from ``update``, set the
        revision to ``expected_revision + 1``, set ``updated_at``, append ``steps``
        with fresh step seqs, and append ``transitions`` with fresh transition seqs,
        resolving each ``step_index`` to the seq of the step it names. On any error
        nothing is written. Returns a copy of the run row as it is after the commit.
        """

    @abstractmethod
    def list_runs(
        self,
        *,
        status: RunStatus | None = None,
        machine_name: str | None = None,
    ) -> list[RunRow]:
        """Return run rows matching every given filter, in creation order.

        ``None`` for a filter means it does not filter.
        """

    @abstractmethod
    def get_history(self, run_id: str) -> tuple[list[StepRow], list[TransitionRow]]:
        """Return ``(steps, transitions)`` of a run, each ordered by ascending ``seq``.

        Raises ``RunNotFoundError`` if no such run exists.
        """
