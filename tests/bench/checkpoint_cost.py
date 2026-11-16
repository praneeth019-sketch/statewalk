"""Informal checkpoint-cost benchmark for SQLiteStore (design check F3).

Runs N trivial states in one run on a SQLiteStore in a temporary directory, which commits once per
state with synchronous=FULL, and prints the states per second. This is an informal measurement for
the owner, not a pass/fail gate, and it is not collected by pytest.

Usage: uv run --frozen python tests/bench/checkpoint_cost.py
"""

from __future__ import annotations

import shutil
import tempfile
import time
from pathlib import Path

from statewalk import Runner, SQLiteStore, StateExecutor, StateMachine, WorkflowContext

N_STATES = 500
FULLFSYNC_NOTE = (
    "F3 note: macOS fullfsync is unverified. On macOS, synchronous=FULL may not flush the drive "
    "cache (PRAGMA fullfsync is not set), so this rate does not show power-loss cost on macOS."
)


class _Ctx(WorkflowContext):
    count: int = 0


class _Noop(StateExecutor[_Ctx]):
    def execute(self, ctx: _Ctx) -> _Ctx:
        return ctx


def _build_machine(n: int) -> StateMachine[_Ctx]:
    machine: StateMachine[_Ctx] = StateMachine("bench", context_type=_Ctx, start="s0")
    for i in range(n):
        successor = (f"s{i + 1}",) if i + 1 < n else ()
        machine.add_state(f"s{i}", _Noop(), next=successor)
    return machine


def run_benchmark(n: int, directory: Path) -> float:
    """Run n states on a SQLiteStore under directory; return states per second."""
    store = SQLiteStore(directory / "bench.db")
    runner: Runner[_Ctx] = Runner(_build_machine(n), store)
    started = time.perf_counter()
    runner.run("run-0001", _Ctx())
    elapsed = time.perf_counter() - started
    return n / elapsed


def main() -> None:
    directory = Path(tempfile.mkdtemp(prefix="statewalk-bench-"))
    try:
        rate = run_benchmark(N_STATES, directory)
    finally:
        shutil.rmtree(directory, ignore_errors=True)
    print(f"N={N_STATES} states, SQLiteStore, one run")
    print(f"states_per_second={rate:.1f}")
    print(FULLFSYNC_NOTE)


if __name__ == "__main__":
    main()
