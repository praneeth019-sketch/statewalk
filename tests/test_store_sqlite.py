"""SQLiteStore-specific tests: file setup, schema guard, atomicity, seams and concurrency.

The shared behaviour is covered by tests/test_store_conformance.py; this module covers what
only the SQLite backend has (files, pragmas, WAL, transactions, fault injection).
"""

from __future__ import annotations

import os
import sqlite3
import stat
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest

from statewalk.errors import ConflictError, RunNotFoundError, StoreError
from statewalk.records import RunRow, RunStatus
from statewalk.store import SQLiteStore
from tests.store_conformance import (
    NOW,
    make_run,
    make_step,
    make_transition,
    make_update,
)


class _FaultyStore(SQLiteStore):
    """Records what ``_before_commit`` sees and raises there when ``fail`` is set."""

    def __init__(self, path: Path, *, fail: bool) -> None:
        super().__init__(path)
        self.fail = fail
        self.step_rows_seen: list[int] = []

    def _before_commit(self, conn: sqlite3.Connection) -> None:
        self.step_rows_seen.append(conn.execute("SELECT COUNT(*) FROM steps").fetchone()[0])
        if self.fail:
            raise RuntimeError("injected fault")


class _CountingStore(SQLiteStore):
    """Records every ``_after_commit`` call and the revision visible to a reader at that time."""

    def __init__(self, path: Path) -> None:
        super().__init__(path)
        self.after_calls = 0
        self.visible_revision: list[int] = []

    def _after_commit(self) -> None:
        self.after_calls += 1
        row = self.get_run("run-1")
        assert row is not None
        self.visible_revision.append(row.revision)


def _commit_one_step(store: SQLiteStore, run_id: str, expected_revision: int) -> RunRow:
    return store.commit(
        run_id,
        expected_revision=expected_revision,
        update=make_update(position="s1", step_count=1),
        steps=[make_step(0, "s1")],
        transitions=[make_transition(0, "start", "s1")],
    )


# ----- file and schema -------------------------------------------------------------------


@pytest.mark.skipif(os.name != "posix", reason="POSIX file modes only")
def test_new_database_file_is_owner_only(tmp_path: Path) -> None:
    path = tmp_path / "runs.db"
    SQLiteStore(path)
    assert stat.S_IMODE(os.stat(path).st_mode) == 0o600


def test_first_use_sets_schema_version_one(tmp_path: Path) -> None:
    path = tmp_path / "runs.db"
    SQLiteStore(path)
    raw = sqlite3.connect(path)
    try:
        assert raw.execute("PRAGMA user_version").fetchone()[0] == 1
    finally:
        raw.close()


def test_newer_schema_version_is_rejected(tmp_path: Path) -> None:
    path = tmp_path / "runs.db"
    SQLiteStore(path)
    raw = sqlite3.connect(path)
    raw.execute("PRAGMA user_version = 2")
    raw.close()
    with pytest.raises(StoreError, match="newer"):
        SQLiteStore(path)


def test_corrupted_database_file_raises_store_error(tmp_path: Path) -> None:
    path = tmp_path / "runs.db"
    path.write_bytes(b"this is definitely not an sqlite database " * 100)
    with pytest.raises(StoreError):
        SQLiteStore(path)


def test_missing_parent_directory_raises_store_error(tmp_path: Path) -> None:
    with pytest.raises(StoreError, match="does not exist"):
        SQLiteStore(tmp_path / "missing" / "runs.db")


@pytest.mark.skipif(os.name != "posix", reason="POSIX directory modes only")
def test_unwritable_parent_directory_raises_store_error(tmp_path: Path) -> None:
    if hasattr(os, "geteuid") and os.geteuid() == 0:
        pytest.skip("root ignores directory permissions")
    locked = tmp_path / "locked"
    locked.mkdir()
    locked.chmod(0o500)
    try:
        with pytest.raises(StoreError, match="not writable"):
            SQLiteStore(locked / "runs.db")
    finally:
        locked.chmod(0o700)


def test_path_is_required_and_busy_timeout_validated(tmp_path: Path) -> None:
    with pytest.raises(TypeError):
        SQLiteStore()  # type: ignore[call-arg]
    with pytest.raises(ValueError):
        SQLiteStore(tmp_path / "runs.db", busy_timeout=-1.0)


def test_reopen_persists_runs_and_history(tmp_path: Path) -> None:
    path = tmp_path / "runs.db"
    first = SQLiteStore(path)
    first.create_run(make_run("run-1"))
    committed = _commit_one_step(first, "run-1", 0)

    second = SQLiteStore(path)
    assert second.get_run("run-1") == committed
    steps, transitions = second.get_history("run-1")
    assert [s.seq for s in steps] == [1]
    assert [(t.seq, t.step_seq) for t in transitions] == [(1, 1)]


def test_naive_datetime_is_rejected_and_nothing_is_stored(tmp_path: Path) -> None:
    store = SQLiteStore(tmp_path / "runs.db")
    naive = make_run("run-1").model_copy(update={"created_at": NOW.replace(tzinfo=None)})
    with pytest.raises(ValueError):
        store.create_run(naive)
    assert store.get_run("run-1") is None


# ----- connections -----------------------------------------------------------------------


def test_every_connection_applies_synchronous_fk_and_busy_timeout(tmp_path: Path) -> None:
    store = SQLiteStore(tmp_path / "runs.db", busy_timeout=12.5)
    for _ in range(3):
        conn = store._connect()
        try:
            assert conn.execute("PRAGMA synchronous").fetchone()[0] == 2
            assert conn.execute("PRAGMA foreign_keys").fetchone()[0] == 1
            assert conn.execute("PRAGMA busy_timeout").fetchone()[0] == 12500
        finally:
            conn.close()


def test_journal_mode_is_wal_from_a_plain_connection(tmp_path: Path) -> None:
    path = tmp_path / "runs.db"
    SQLiteStore(path)
    plain = sqlite3.connect(path)
    try:
        assert plain.execute("PRAGMA journal_mode").fetchone()[0] == "wal"
    finally:
        plain.close()


# ----- atomicity and seams ---------------------------------------------------------------


@pytest.mark.ac("AC-016")
def test_exception_before_commit_leaves_nothing_written(tmp_path: Path) -> None:
    path = tmp_path / "runs.db"
    plain = SQLiteStore(path)
    plain.create_run(make_run("run-1"))
    faulty = _FaultyStore(path, fail=True)

    with pytest.raises(RuntimeError, match="injected fault"):
        _commit_one_step(faulty, "run-1", 0)

    assert faulty.step_rows_seen == [1]  # the seam ran after the step insert
    assert plain.get_run("run-1") == make_run("run-1")
    assert plain.get_history("run-1") == ([], [])

    faulty.fail = False
    committed = _commit_one_step(plain, "run-1", 0)
    assert committed.revision == 1


@pytest.mark.ac("AC-016")
def test_failed_run_update_rolls_back_the_whole_commit(tmp_path: Path) -> None:
    store = SQLiteStore(tmp_path / "runs.db")
    store.create_run(make_run("run-1"))
    # A running run must have a position; the UPDATE violates the CHECK before any step is
    # inserted, and the failure must leave the run and its history untouched.
    with pytest.raises(StoreError):
        store.commit(
            "run-1",
            expected_revision=0,
            update=make_update(status=RunStatus.RUNNING, position=None),
            steps=[make_step(0, "s1")],
            transitions=[make_transition(0, "start", "s1")],
        )
    assert store.get_run("run-1") == make_run("run-1")
    assert store.get_history("run-1") == ([], [])


def test_after_commit_runs_once_per_success_and_sees_the_new_row(tmp_path: Path) -> None:
    path = tmp_path / "runs.db"
    store = _CountingStore(path)
    store.create_run(make_run("run-1"))
    _commit_one_step(store, "run-1", 0)
    assert store.after_calls == 1
    assert store.visible_revision == [1]

    with pytest.raises(ConflictError):
        _commit_one_step(store, "run-1", 0)
    assert store.after_calls == 1


def test_after_commit_not_called_when_commit_fails(tmp_path: Path) -> None:
    path = tmp_path / "runs.db"
    store = _CountingStore(path)
    store.create_run(make_run("run-1"))
    with pytest.raises(RunNotFoundError):
        _commit_one_step(store, "missing-run", 0)
    assert store.after_calls == 0


# ----- identifiers and concurrency -------------------------------------------------------


def test_ids_with_quotes_and_sql_metacharacters_are_stored_safely(tmp_path: Path) -> None:
    store = SQLiteStore(tmp_path / "runs.db")
    evil_id = "run'); DROP TABLE runs; --\" \\ %_ ../x"
    evil_machine = "mach'ine\"; DELETE FROM runs; --"
    store.create_run(make_run("run-ok"))
    store.create_run(make_run(evil_id, machine=evil_machine))
    committed = _commit_one_step(store, evil_id, 0)

    assert store.get_run(evil_id) == committed
    steps, transitions = store.get_history(evil_id)
    assert len(steps) == 1 and len(transitions) == 1
    assert [r.run_id for r in store.list_runs(machine_name=evil_machine)] == [evil_id]
    assert store.list_runs(machine_name="x' OR '1'='1") == []
    assert store.get_run("run-ok") is not None


def test_threads_sharing_one_store_have_exactly_one_winner(tmp_path: Path) -> None:
    store = SQLiteStore(tmp_path / "runs.db")
    store.create_run(make_run("run-1"))
    barrier = threading.Barrier(8)

    def attempt(index: int) -> str:
        barrier.wait()
        try:
            store.commit(
                "run-1",
                expected_revision=0,
                update=make_update(position=f"s{index}"),
            )
        except ConflictError:
            return "lost"
        return "won"

    with ThreadPoolExecutor(max_workers=8) as pool:
        outcomes = list(pool.map(attempt, range(8)))

    assert outcomes.count("won") == 1
    row = store.get_run("run-1")
    assert row is not None and row.revision == 1


def test_threads_writing_different_runs_keep_history_intact(tmp_path: Path) -> None:
    store = SQLiteStore(tmp_path / "runs.db")
    rounds = 5

    def writer(index: int) -> None:
        run_id = f"run-{index}"
        store.create_run(make_run(run_id))
        for revision in range(rounds):
            _commit_one_step(store, run_id, revision)

    with ThreadPoolExecutor(max_workers=6) as pool:
        list(pool.map(writer, range(6)))

    for index in range(6):
        run_id = f"run-{index}"
        row = store.get_run(run_id)
        assert row is not None and row.revision == rounds
        steps, transitions = store.get_history(run_id)
        assert [s.seq for s in steps] == list(range(1, rounds + 1))
        assert [t.seq for t in transitions] == list(range(1, rounds + 1))

