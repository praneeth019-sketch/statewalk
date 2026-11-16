"""SQLite-backed store: one database file in WAL mode, one short-lived connection per call.

Every write is one ``BEGIN IMMEDIATE`` transaction, so writers are serialised by SQLite and
the revision check decides which of two competing commits wins. ``synchronous`` and
``busy_timeout`` are per-connection settings, so every connection applies them.
"""

from __future__ import annotations

import enum
import math
import os
import sqlite3
from collections.abc import Callable, Sequence
from datetime import datetime, timezone
from typing import TypeVar

from statewalk.errors import ConflictError, RunAlreadyExistsError, RunNotFoundError, StoreError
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

__all__ = ["SQLiteStore"]

SCHEMA_VERSION = 1

_T = TypeVar("_T")

_SCHEMA_STATEMENTS: tuple[str, ...] = (
    """
    CREATE TABLE IF NOT EXISTS runs (
        run_id TEXT PRIMARY KEY,
        machine_name TEXT NOT NULL,
        machine_fingerprint TEXT NOT NULL,
        context_class TEXT NOT NULL,
        context_version INTEGER NOT NULL,
        context_schema_hash TEXT NOT NULL,
        pydantic_version TEXT NOT NULL,
        status TEXT NOT NULL CHECK (status IN ('running', 'waiting', 'failed', 'completed')),
        position TEXT CHECK (position IS NOT NULL OR status = 'completed'),
        context_json TEXT NOT NULL,
        step_count INTEGER NOT NULL,
        revision INTEGER NOT NULL,
        lease_owner TEXT,
        lease_expires_at TEXT,
        error_json TEXT,
        created_at TEXT NOT NULL,
        updated_at TEXT NOT NULL
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS steps (
        run_id TEXT NOT NULL REFERENCES runs (run_id),
        seq INTEGER NOT NULL,
        kind TEXT NOT NULL,
        state TEXT NOT NULL,
        started_at TEXT NOT NULL,
        ended_at TEXT,
        duration_s REAL,
        error_json TEXT,
        input_json TEXT,
        context_json TEXT,
        PRIMARY KEY (run_id, seq)
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS transitions (
        run_id TEXT NOT NULL REFERENCES runs (run_id),
        seq INTEGER NOT NULL,
        step_seq INTEGER NOT NULL,
        from_state TEXT NOT NULL,
        to_state TEXT NOT NULL,
        chosen_by TEXT NOT NULL,
        router TEXT,
        at TEXT NOT NULL,
        PRIMARY KEY (run_id, seq),
        FOREIGN KEY (run_id, step_seq) REFERENCES steps (run_id, seq)
    )
    """,
    "CREATE INDEX IF NOT EXISTS runs_machine_status ON runs (machine_name, status)",
)

_RUN_COLUMNS = (
    "run_id, machine_name, machine_fingerprint, context_class, context_version, "
    "context_schema_hash, pydantic_version, status, position, context_json, step_count, "
    "revision, lease_owner, lease_expires_at, error_json, created_at, updated_at"
)
_INSERT_RUN = (
    f"INSERT INTO runs ({_RUN_COLUMNS}) "
    "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)"
)
_UPDATE_RUN = (
    "UPDATE runs SET status = ?, position = ?, context_json = ?, step_count = ?, "
    "lease_owner = ?, lease_expires_at = ?, error_json = ?, context_schema_hash = ?, "
    "pydantic_version = ?, context_class = ?, context_version = ?, revision = ?, "
    "updated_at = ? WHERE run_id = ? AND revision = ?"
)
_INSERT_STEP = (
    "INSERT INTO steps (run_id, seq, kind, state, started_at, ended_at, duration_s, "
    "error_json, input_json, context_json) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)"
)
_INSERT_TRANSITION = (
    "INSERT INTO transitions (run_id, seq, step_seq, from_state, to_state, chosen_by, "
    "router, at) VALUES (?, ?, ?, ?, ?, ?, ?, ?)"
)
_MAX_STEP_SEQ = "SELECT COALESCE(MAX(seq), 0) FROM steps WHERE run_id = ?"
_MAX_TRANSITION_SEQ = "SELECT COALESCE(MAX(seq), 0) FROM transitions WHERE run_id = ?"


def _iso(value: datetime) -> str:
    if value.tzinfo is None or value.utcoffset() is None:
        raise ValueError("statewalk stores only timezone-aware datetimes")
    return value.astimezone(timezone.utc).isoformat()


def _iso_opt(value: datetime | None) -> str | None:
    return None if value is None else _iso(value)


def _parse_opt(text: str | None) -> datetime | None:
    return None if text is None else datetime.fromisoformat(text)


def _enum_value(value: enum.Enum | str) -> str:
    return value.value if isinstance(value, enum.Enum) else value


def _store_error(action: str, exc: sqlite3.Error) -> StoreError:
    text = str(exc)
    if "locked" in text or "busy" in text.lower():
        return StoreError(f"{action}: database is locked, busy_timeout expired ({text})")
    return StoreError(f"{action}: {text}")


def _rollback(conn: sqlite3.Connection) -> None:
    try:
        if conn.in_transaction:
            conn.execute("ROLLBACK")
    except sqlite3.Error:
        pass  # the connection is closed right after; the transaction dies with it


def _check_location(path: str) -> None:
    if not path:
        raise StoreError("database path must not be empty")
    if os.path.isdir(path):
        raise StoreError(f"database path is a directory: {path!r}")
    parent = os.path.dirname(os.path.abspath(path))
    if not os.path.isdir(parent):
        raise StoreError(f"database directory does not exist: {parent!r}")
    if not os.access(parent, os.W_OK | os.X_OK):
        raise StoreError(f"database directory is not writable: {parent!r}")


def _ensure_file(path: str) -> None:
    """Create the database file with owner-only permissions if it does not exist yet."""
    try:
        fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    except FileExistsError:
        return
    except OSError as exc:
        raise StoreError(f"cannot create database file {path!r}: {exc}") from exc
    os.close(fd)


def _run_params(row: RunRow) -> tuple[object, ...]:
    return (
        row.run_id,
        row.machine_name,
        row.machine_fingerprint,
        row.context_class,
        row.context_version,
        row.context_schema_hash,
        row.pydantic_version,
        _enum_value(row.status),
        row.position,
        row.context_json,
        row.step_count,
        row.revision,
        row.lease_owner,
        _iso_opt(row.lease_expires_at),
        row.error_json,
        _iso(row.created_at),
        _iso(row.updated_at),
    )


def _run_from_row(row: sqlite3.Row) -> RunRow:
    return RunRow(
        run_id=row["run_id"],
        machine_name=row["machine_name"],
        machine_fingerprint=row["machine_fingerprint"],
        context_class=row["context_class"],
        context_version=row["context_version"],
        context_schema_hash=row["context_schema_hash"],
        pydantic_version=row["pydantic_version"],
        status=RunStatus(row["status"]),
        position=row["position"],
        context_json=row["context_json"],
        step_count=row["step_count"],
        revision=row["revision"],
        lease_owner=row["lease_owner"],
        lease_expires_at=_parse_opt(row["lease_expires_at"]),
        error_json=row["error_json"],
        created_at=datetime.fromisoformat(row["created_at"]),
        updated_at=datetime.fromisoformat(row["updated_at"]),
    )


def _step_from_row(row: sqlite3.Row) -> StepRow:
    return StepRow(
        run_id=row["run_id"],
        seq=row["seq"],
        kind=StepKind(row["kind"]),
        state=row["state"],
        started_at=datetime.fromisoformat(row["started_at"]),
        ended_at=_parse_opt(row["ended_at"]),
        duration_s=row["duration_s"],
        error_json=row["error_json"],
        input_json=row["input_json"],
        context_json=row["context_json"],
    )


def _transition_from_row(row: sqlite3.Row) -> TransitionRow:
    return TransitionRow(
        run_id=row["run_id"],
        seq=row["seq"],
        step_seq=row["step_seq"],
        from_state=row["from_state"],
        to_state=row["to_state"],
        chosen_by=ChosenBy(row["chosen_by"]),
        router=row["router"],
        at=datetime.fromisoformat(row["at"]),
    )


class SQLiteStore(Store):
    """Store that keeps runs, steps and transitions in one SQLite file.

    ``path`` is required; there is no default location. ``busy_timeout`` is in seconds and
    applies to every connection. Opening the store creates the file (mode ``0o600`` on
    POSIX) and the schema on first use, and raises ``StoreError`` if the file is not a
    database, is newer than this release, or cannot be written.
    """

    def __init__(self, path: str | os.PathLike[str], *, busy_timeout: float = 30.0) -> None:
        if not math.isfinite(busy_timeout) or busy_timeout < 0:
            raise ValueError("busy_timeout must be a finite, non-negative number of seconds")
        self._path = os.fspath(path)
        self._busy_ms = round(busy_timeout * 1000)
        _check_location(self._path)
        _ensure_file(self._path)
        self._initialise()

    # ----- connections and transactions -------------------------------------------------

    def _connect(self) -> sqlite3.Connection:
        """Open a new connection with this store's per-connection settings applied."""
        try:
            conn = sqlite3.connect(self._path, isolation_level=None, timeout=self._busy_ms / 1000)
        except sqlite3.Error as exc:
            raise _store_error("open database", exc) from exc
        conn.row_factory = sqlite3.Row
        try:
            conn.execute(f"PRAGMA busy_timeout = {self._busy_ms}")
            conn.execute("PRAGMA synchronous = FULL")
            conn.execute("PRAGMA foreign_keys = ON")
        except sqlite3.Error as exc:
            conn.close()
            raise _store_error("configure connection", exc) from exc
        return conn

    def _initialise(self) -> None:
        def enable_wal(conn: sqlite3.Connection) -> None:
            mode = conn.execute("PRAGMA journal_mode = WAL").fetchone()[0]
            if str(mode).lower() != "wal":
                raise StoreError(f"could not enable WAL mode, SQLite reports {mode!r}")

        self._with_connection("enable WAL mode", enable_wal)
        self._write("create schema", self._create_schema)

    @staticmethod
    def _create_schema(conn: sqlite3.Connection) -> None:
        version = conn.execute("PRAGMA user_version").fetchone()[0]
        if version > SCHEMA_VERSION:
            raise StoreError(
                f"database schema version {version} is newer than this release supports "
                f"({SCHEMA_VERSION})"
            )
        if version == 0:
            for statement in _SCHEMA_STATEMENTS:
                conn.execute(statement)
            conn.execute(f"PRAGMA user_version = {SCHEMA_VERSION}")

    def _with_connection(self, action: str, work: Callable[[sqlite3.Connection], _T]) -> _T:
        """Run ``work`` on a fresh connection outside any explicit transaction."""
        conn = self._connect()
        try:
            return work(conn)
        except sqlite3.Error as exc:
            raise _store_error(action, exc) from exc
        finally:
            conn.close()

    def _write(self, action: str, work: Callable[[sqlite3.Connection], _T]) -> _T:
        """Run ``work`` inside one ``BEGIN IMMEDIATE`` transaction; roll back on any error."""
        conn = self._connect()
        try:
            try:
                conn.execute("BEGIN IMMEDIATE")
            except sqlite3.Error as exc:
                raise _store_error(action, exc) from exc
            try:
                result = work(conn)
                conn.execute("COMMIT")
            except sqlite3.Error as exc:
                _rollback(conn)
                raise _store_error(action, exc) from exc
            except BaseException:
                _rollback(conn)
                raise
            return result
        finally:
            conn.close()

    # ----- public API -------------------------------------------------------------------

    def create_run(self, row: RunRow) -> None:
        def insert(conn: sqlite3.Connection) -> None:
            exists = conn.execute("SELECT 1 FROM runs WHERE run_id = ?", (row.run_id,))
            if exists.fetchone() is not None:
                raise RunAlreadyExistsError(row.run_id)
            conn.execute(_INSERT_RUN, _run_params(row))

        self._write("create run", insert)

    def get_run(self, run_id: str) -> RunRow | None:
        def select(conn: sqlite3.Connection) -> RunRow | None:
            found = conn.execute(f"SELECT {_RUN_COLUMNS} FROM runs WHERE run_id = ?", (run_id,))
            record = found.fetchone()
            return None if record is None else _run_from_row(record)

        return self._with_connection("read run", select)

    def commit(
        self,
        run_id: str,
        *,
        expected_revision: int,
        update: RunUpdate,
        steps: Sequence[NewStep] = (),
        transitions: Sequence[NewTransition] = (),
    ) -> RunRow:
        def apply(conn: sqlite3.Connection) -> RunRow:
            current = conn.execute(
                "SELECT revision FROM runs WHERE run_id = ?", (run_id,)
            ).fetchone()
            if current is None:
                raise RunNotFoundError(run_id)
            if current["revision"] != expected_revision:
                raise ConflictError(
                    f"run {run_id!r}: expected revision {expected_revision}, "
                    f"stored revision is {current['revision']}"
                )
            for transition in transitions:
                if not 0 <= transition.step_index < len(steps):
                    raise ValueError(
                        f"transition step_index {transition.step_index} does not index "
                        f"the {len(steps)} new step(s)"
                    )

            updated = conn.execute(
                _UPDATE_RUN,
                (
                    _enum_value(update.status),
                    update.position,
                    update.context_json,
                    update.step_count,
                    update.lease_owner,
                    _iso_opt(update.lease_expires_at),
                    update.error_json,
                    update.context_schema_hash,
                    update.pydantic_version,
                    update.context_class,
                    update.context_version,
                    expected_revision + 1,
                    _iso(update.updated_at),
                    run_id,
                    expected_revision,
                ),
            )
            if updated.rowcount != 1:
                raise ConflictError(f"run {run_id!r}: revision changed during commit")

            base_step = conn.execute(_MAX_STEP_SEQ, (run_id,)).fetchone()[0]
            step_seqs = [base_step + offset + 1 for offset in range(len(steps))]
            conn.executemany(
                _INSERT_STEP,
                [
                    (
                        run_id,
                        seq,
                        _enum_value(step.kind),
                        step.state,
                        _iso(step.started_at),
                        _iso_opt(step.ended_at),
                        step.duration_s,
                        step.error_json,
                        step.input_json,
                        step.context_json,
                    )
                    for seq, step in zip(step_seqs, steps)
                ],
            )

            base_transition = conn.execute(_MAX_TRANSITION_SEQ, (run_id,)).fetchone()[0]
            conn.executemany(
                _INSERT_TRANSITION,
                [
                    (
                        run_id,
                        base_transition + offset + 1,
                        step_seqs[transition.step_index],
                        transition.from_state,
                        transition.to_state,
                        _enum_value(transition.chosen_by),
                        transition.router,
                        _iso(transition.at),
                    )
                    for offset, transition in enumerate(transitions)
                ],
            )

            found = conn.execute(f"SELECT {_RUN_COLUMNS} FROM runs WHERE run_id = ?", (run_id,))
            result = _run_from_row(found.fetchone())
            self._before_commit(conn)
            return result

        result = self._write("commit", apply)
        self._after_commit()
        return result

    def list_runs(
        self,
        *,
        status: RunStatus | None = None,
        machine_name: str | None = None,
    ) -> list[RunRow]:
        clauses: list[str] = []
        params: list[str] = []
        if status is not None:
            clauses.append("status = ?")
            params.append(_enum_value(status))
        if machine_name is not None:
            clauses.append("machine_name = ?")
            params.append(machine_name)
        where = f" WHERE {' AND '.join(clauses)}" if clauses else ""
        sql = f"SELECT {_RUN_COLUMNS} FROM runs{where} ORDER BY rowid"

        def select(conn: sqlite3.Connection) -> list[RunRow]:
            return [_run_from_row(record) for record in conn.execute(sql, params).fetchall()]

        return self._with_connection("list runs", select)

    def get_history(self, run_id: str) -> tuple[list[StepRow], list[TransitionRow]]:
        def select(conn: sqlite3.Connection) -> tuple[list[StepRow], list[TransitionRow]]:
            exists = conn.execute("SELECT 1 FROM runs WHERE run_id = ?", (run_id,))
            if exists.fetchone() is None:
                raise RunNotFoundError(run_id)
            step_rows = conn.execute(
                "SELECT run_id, seq, kind, state, started_at, ended_at, duration_s, "
                "error_json, input_json, context_json FROM steps WHERE run_id = ? ORDER BY seq",
                (run_id,),
            ).fetchall()
            transition_rows = conn.execute(
                "SELECT run_id, seq, step_seq, from_state, to_state, chosen_by, router, at "
                "FROM transitions WHERE run_id = ? ORDER BY seq",
                (run_id,),
            ).fetchall()
            return (
                [_step_from_row(record) for record in step_rows],
                [_transition_from_row(record) for record in transition_rows],
            )

        return self._with_connection("read history", select)

    # ----- private test seams -----------------------------------------------------------

    def _before_commit(self, conn: sqlite3.Connection) -> None:
        """Test-only fault-injection seam: runs after all writes of a commit, before COMMIT.

        Default is a no-op. An exception raised here rolls the whole commit back. Not part
        of the public API.
        """

    def _after_commit(self) -> None:
        """Test-only fault-injection seam: runs after a successful COMMIT. Default no-op.

        Not part of the public API.
        """
