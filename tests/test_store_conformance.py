"""Runs the store conformance suite against the store fixture and a delegating wrapper."""

from __future__ import annotations

from collections.abc import Sequence

import pytest

from statewalk.records import (
    NewStep,
    NewTransition,
    RunRow,
    RunStatus,
    RunUpdate,
    StepRow,
    TransitionRow,
)
from statewalk.store import InMemoryStore, Store
from tests.store_conformance import StoreConformance


class TestStoreConformance(StoreConformance):
    """Runs against every ``store`` fixture param (memory, sqlite)."""


class DelegatingStore(Store):
    """Custom Store subclass that forwards every call to an InMemoryStore."""

    def __init__(self, inner: Store) -> None:
        self._inner = inner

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


class TestDelegatingStoreConformance(StoreConformance):
    """A Store subclass wrapping InMemoryStore must pass the same suite."""

    @pytest.fixture
    def store(self) -> Store:
        return DelegatingStore(InMemoryStore())
