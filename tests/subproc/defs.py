"""Importable definitions shared by the parent tests and the child worker processes.

Everything a stored run refers to by name (context classes, wait input models, executors,
machine builders) lives in this module, so qualified names and machine fingerprints match
across processes. Nothing here is defined in ``__main__``.
"""

from __future__ import annotations

import os
import time
from pathlib import Path
from typing import Any, ClassVar

from pydantic import BaseModel, Field

from statewalk import StateExecutor, StateMachine, WorkflowContext

__all__ = [
    "BARRIER_TIMEOUT_S",
    "CONTEXT_VARIANTS",
    "CRASH_EXIT_CODE",
    "Append",
    "Approval",
    "BarrierTimeout",
    "Crash",
    "Ctx",
    "CtxBumped",
    "CtxExtra",
    "Hold",
    "build_machine",
    "wait_for_file",
    "wait_for_peers",
]

CRASH_EXIT_CODE = 1
BARRIER_TIMEOUT_S = 30.0


class BarrierTimeout(RuntimeError):
    """A file barrier did not open in time; the test fails instead of hanging."""


class Ctx(WorkflowContext):
    """The context of every cross-process machine (schema_version 1)."""

    log: list[str] = Field(default_factory=list)
    approved: bool = False
    note: str = ""


class CtxBumped(Ctx):
    """Same fields, schema_version bumped to 2 (used by the drift tests).

    Its ``__name__`` and ``__qualname__`` are reset to ``Ctx`` below so the stored class name
    still matches; only the version differs.
    """

    schema_version: ClassVar[int] = 2


class CtxExtra(Ctx):
    """One extra field, schema_version left at 1 (same-version schema change)."""

    extra_flag: bool = False


for _variant in (CtxBumped, CtxExtra):
    _variant.__name__ = "Ctx"
    _variant.__qualname__ = "Ctx"

CONTEXT_VARIANTS: dict[str, type[Ctx]] = {"base": Ctx, "bumped": CtxBumped, "extra": CtxExtra}


class Approval(BaseModel):
    """Input of the gate wait state."""

    approved: bool
    note: str = ""


class Append(StateExecutor[Any]):
    """Appends its name to ``log``."""

    def __init__(self, name: str) -> None:
        self._name = name

    def execute(self, ctx: Any) -> Any:
        return ctx.model_copy(update={"log": [*ctx.log, self._name]})


class Crash(StateExecutor[Any]):
    """Kills the process with os._exit before it returns. No Python cleanup runs."""

    def __init__(self, name: str) -> None:
        self._name = name

    def execute(self, ctx: Any) -> Any:
        os._exit(CRASH_EXIT_CODE)


class Hold(StateExecutor[Any]):
    """Announces entry by creating ``entered``, then blocks until ``release`` exists."""

    def __init__(self, entered: Path, release: Path) -> None:
        self._entered = entered
        self._release = release

    def execute(self, ctx: Any) -> Any:
        self._entered.touch()
        wait_for_file(self._release)
        return ctx.model_copy(update={"log": [*ctx.log, "work"]})


def wait_for_file(path: Path, timeout: float = BARRIER_TIMEOUT_S) -> None:
    """Poll until ``path`` exists; raise BarrierTimeout after ``timeout`` seconds."""
    deadline = time.monotonic() + timeout
    while not path.exists():
        if time.monotonic() >= deadline:
            raise BarrierTimeout(f"barrier file {path} did not appear within {timeout} s")
        time.sleep(0.01)


def wait_for_peers(barrier_dir: Path, count: int, timeout: float = BARRIER_TIMEOUT_S) -> None:
    """Announce this process by creating a ready file, then wait until ``count`` exist."""
    (barrier_dir / f"ready-{os.getpid()}").touch()
    deadline = time.monotonic() + timeout
    while len(list(barrier_dir.glob("ready-*"))) < count:
        if time.monotonic() >= deadline:
            raise BarrierTimeout(f"only some of {count} peers reached {barrier_dir} in {timeout} s")
        time.sleep(0.01)


def build_machine(
    kind: str,
    *,
    ctx_type: type[Ctx] = Ctx,
    crash: bool = False,
    hold: tuple[Path, Path] | None = None,
) -> StateMachine[Any]:
    """Build one of the named machines. The same kind always yields the same fingerprint.

    gate:     prep -> gate (wait, Approval) -> finish
    terminal: prep -> gate (wait, Approval), gate is terminal
    linear:   a -> b -> c; ``crash`` makes b call os._exit
    blocking: prep -> gate (wait, Approval) -> work -> finish; ``hold`` makes work block
    """
    machine: StateMachine[Any]
    if kind == "gate":
        machine = StateMachine("gate-flow", context_type=ctx_type, start="prep")
        machine.add_state("prep", Append("prep"), next=["gate"])
        machine.add_wait("gate", input_type=Approval, next=["finish"])
        machine.add_state("finish", Append("finish"))
    elif kind == "terminal":
        machine = StateMachine("terminal-flow", context_type=ctx_type, start="prep")
        machine.add_state("prep", Append("prep"), next=["gate"])
        machine.add_wait("gate", input_type=Approval)
    elif kind == "linear":
        machine = StateMachine("linear-flow", context_type=ctx_type, start="a")
        machine.add_state("a", Append("a"), next=["b"])
        machine.add_state("b", Crash("b") if crash else Append("b"), next=["c"])
        machine.add_state("c", Append("c"))
    elif kind == "blocking":
        machine = StateMachine("blocking-flow", context_type=ctx_type, start="prep")
        machine.add_state("prep", Append("prep"), next=["gate"])
        machine.add_wait("gate", input_type=Approval, next=["work"])
        work = Hold(*hold) if hold is not None else Append("work")
        machine.add_state("work", work, next=["finish"])
        machine.add_state("finish", Append("finish"))
    else:
        raise ValueError(f"unknown machine kind {kind!r}")
    machine.validate()
    return machine
