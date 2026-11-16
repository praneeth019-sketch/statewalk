"""Parent-side helpers: start the worker in a child process and read rows without the engine.

Children run ``sys.executable -m tests.subproc.worker`` with the repository root as the
working directory, so the ``tests`` package and the installed ``statewalk`` are importable.
"""

from __future__ import annotations

import json
import sqlite3
import subprocess
import sys
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

__all__ = [
    "LATER",
    "REPO_ROOT",
    "T0",
    "T0_DT",
    "Child",
    "finish",
    "kill_if_running",
    "raw_rows",
    "run_worker",
    "spawn_worker",
    "wait_for_path",
    "write_raw",
]

REPO_ROOT = Path(__file__).resolve().parents[2]
CHILD_TIMEOUT_S = 120.0
T0 = "2026-01-01T00:00:00+00:00"
T0_DT = datetime(2026, 1, 1, tzinfo=timezone.utc)
# Two hours after T0: past the default one-hour lease taken at T0.
LATER = "2026-01-01T02:00:00+00:00"


@dataclass(frozen=True)
class Child:
    """Outcome of one worker process."""

    returncode: int
    stdout: str
    stderr: str

    @property
    def payload(self) -> dict[str, Any] | None:
        """The JSON object on the last stdout line, or None when the child printed nothing."""
        lines = [line for line in self.stdout.splitlines() if line.strip()]
        if not lines:
            return None
        parsed: dict[str, Any] = json.loads(lines[-1])
        return parsed

    @property
    def error(self) -> str | None:
        payload = self.payload
        if payload is None or payload.get("ok"):
            return None
        error: str = payload["error"]
        return error


def _command(command: str, db: Path, run_id: str, extra: tuple[str, ...]) -> list[str]:
    return [
        sys.executable,
        "-m",
        "tests.subproc.worker",
        command,
        "--db",
        str(db),
        "--run",
        run_id,
        *extra,
    ]


def run_worker(
    command: str, db: Path, run_id: str, *extra: str, timeout: float = CHILD_TIMEOUT_S
) -> Child:
    """Run one worker to completion and return its outcome."""
    proc = subprocess.run(
        _command(command, db, run_id, extra),
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        timeout=timeout,
        check=False,
    )
    return Child(proc.returncode, proc.stdout, proc.stderr)


def spawn_worker(command: str, db: Path, run_id: str, *extra: str) -> subprocess.Popen[str]:
    """Start one worker without waiting; collect it with ``finish``."""
    return subprocess.Popen(
        _command(command, db, run_id, extra),
        cwd=REPO_ROOT,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )


def finish(proc: subprocess.Popen[str], timeout: float = CHILD_TIMEOUT_S) -> Child:
    """Wait for a spawned worker and return its outcome."""
    out, err = proc.communicate(timeout=timeout)
    return Child(proc.returncode, out, err)


def kill_if_running(proc: subprocess.Popen[str]) -> None:
    if proc.poll() is None:
        proc.kill()
        proc.communicate()


def wait_for_path(path: Path, proc: subprocess.Popen[str], timeout: float = 30.0) -> None:
    """Poll until ``path`` exists; fail with the child's stderr if it exits first."""
    deadline = time.monotonic() + timeout
    while not path.exists():
        if proc.poll() is not None:
            _, err = proc.communicate()
            raise AssertionError(f"child exited ({proc.returncode}) before {path}: {err}")
        if time.monotonic() >= deadline:
            raise AssertionError(f"{path} did not appear within {timeout} s")
        time.sleep(0.01)


def raw_rows(db: Path, run_id: str) -> tuple[list[tuple[Any, ...]], ...]:
    """Return the run, step and transition rows as raw tuples over a read-only connection."""
    conn = sqlite3.connect(db.as_uri() + "?mode=ro", uri=True)
    try:
        runs = conn.execute("SELECT * FROM runs WHERE run_id = ?", (run_id,)).fetchall()
        steps = conn.execute(
            "SELECT * FROM steps WHERE run_id = ? ORDER BY seq", (run_id,)
        ).fetchall()
        transitions = conn.execute(
            "SELECT * FROM transitions WHERE run_id = ? ORDER BY seq", (run_id,)
        ).fetchall()
    finally:
        conn.close()
    return runs, steps, transitions


def write_raw(db: Path, sql: str, params: tuple[Any, ...]) -> None:
    """Out-of-band write to the database file, used to simulate damaged stored data."""
    conn = sqlite3.connect(db)
    try:
        with conn:
            conn.execute(sql, params)
    finally:
        conn.close()
