"""Typed records and store rows exchanged between the engine, runner and stores.

Context values are carried as JSON text in store rows. ``StepRecord.context`` and
``StepRecord.input`` hold live Python values (typed or plain dict) for history reporting.
"""

from __future__ import annotations

import enum
import traceback as _traceback
from datetime import datetime
from typing import Any, Generic, TypeVar

from pydantic import BaseModel

from statewalk.context import WorkflowContext

__all__ = [
    "MAX_TRACEBACK_CHARS",
    "ChosenBy",
    "ErrorInfo",
    "NewStep",
    "NewTransition",
    "RunHistory",
    "RunInfo",
    "RunResult",
    "RunRow",
    "RunStatus",
    "RunUpdate",
    "StepKind",
    "StepRecord",
    "StepRow",
    "Transition",
    "TransitionRow",
    "truncate_traceback",
]

MAX_TRACEBACK_CHARS = 4000
_TRUNCATED_MARKER = "\n...[truncated]"

_C = TypeVar("_C", bound=WorkflowContext)


class RunStatus(str, enum.Enum):
    """Lifecycle status of a run."""

    RUNNING = "running"
    WAITING = "waiting"
    FAILED = "failed"
    COMPLETED = "completed"


class StepKind(str, enum.Enum):
    """Kind of step recorded in history."""

    EXECUTOR = "executor"
    WAIT = "wait"
    RESUME = "resume"


class ChosenBy(str, enum.Enum):
    """How the next state of a transition was determined."""

    STATIC = "static"
    ROUTER = "router"


def truncate_traceback(text: str, limit: int = MAX_TRACEBACK_CHARS) -> str:
    """Return ``text`` unchanged if it fits in ``limit`` characters, else cut it.

    The returned string never exceeds ``limit`` characters; a marker shows the cut.
    """
    if len(text) <= limit:
        return text
    keep = max(limit - len(_TRUNCATED_MARKER), 0)
    return text[:keep] + _TRUNCATED_MARKER[: limit - keep]


class ErrorInfo(BaseModel):
    """A serializable description of an exception."""

    type: str
    message: str
    traceback: str | None = None

    @classmethod
    def from_exception(cls, exc: BaseException) -> ErrorInfo:
        """Build an ErrorInfo from an exception, truncating the traceback."""
        tb_text = "".join(_traceback.format_exception(type(exc), exc, exc.__traceback__))
        return cls(
            type=type(exc).__qualname__,
            message=str(exc),
            traceback=truncate_traceback(tb_text),
        )


class Transition(BaseModel):
    """A recorded move from one state to another."""

    seq: int
    step_seq: int
    from_state: str
    to_state: str
    chosen_by: ChosenBy
    router: str | None = None
    at: datetime


class StepRecord(BaseModel):
    """A recorded step. Status is derived from ``ended_at``/``error``, not stored."""

    seq: int
    kind: StepKind
    state: str
    started_at: datetime
    ended_at: datetime | None = None
    duration_s: float | None = None
    error: ErrorInfo | None = None
    input: Any = None
    context: Any = None


class RunInfo(BaseModel):
    """Summary of a run as reported to callers."""

    run_id: str
    status: RunStatus
    position: str | None
    expects: str | None = None
    error: ErrorInfo | None = None
    step_count: int
    lease_owner: str | None = None
    lease_expires_at: datetime | None = None
    fingerprint_matches: bool
    revision: int


class RunResult(BaseModel, Generic[_C]):
    """Outcome of a run invocation, with the context typed as the machine's class."""

    run_id: str
    status: RunStatus
    context: _C
    position: str | None
    error: ErrorInfo | None = None
    expects: str | None = None


class RunHistory(BaseModel):
    """Ordered steps and transitions of a run."""

    steps: list[StepRecord] = []
    transitions: list[Transition] = []


class RunRow(BaseModel):
    """Persisted run row; fields match the ``runs`` table. ``expects`` is derived, not stored."""

    run_id: str
    machine_name: str
    machine_fingerprint: str
    context_class: str
    context_version: int
    context_schema_hash: str
    pydantic_version: str
    status: RunStatus
    position: str | None = None
    context_json: str
    step_count: int
    revision: int
    lease_owner: str | None = None
    lease_expires_at: datetime | None = None
    error_json: str | None = None
    created_at: datetime
    updated_at: datetime


class RunUpdate(BaseModel):
    """Full replacement of the mutable run fields; the guard is ``commit(expected_revision=)``."""

    status: RunStatus
    position: str | None = None
    context_json: str
    step_count: int
    lease_owner: str | None = None
    lease_expires_at: datetime | None = None
    error_json: str | None = None
    context_schema_hash: str
    pydantic_version: str
    context_class: str
    context_version: int
    updated_at: datetime


class NewStep(BaseModel):
    """A step to be appended in a commit. ``step_index`` indexes the commit's new steps."""

    step_index: int
    kind: StepKind
    state: str
    started_at: datetime
    ended_at: datetime | None = None
    duration_s: float | None = None
    error_json: str | None = None
    input_json: str | None = None
    context_json: str | None = None


class NewTransition(BaseModel):
    """A transition to be appended in a commit. The store resolves ``step_index`` to ``step_seq``."""

    step_index: int
    from_state: str
    to_state: str
    chosen_by: ChosenBy
    router: str | None = None
    at: datetime


class StepRow(BaseModel):
    """Persisted step row."""

    run_id: str
    seq: int
    kind: StepKind
    state: str
    started_at: datetime
    ended_at: datetime | None = None
    duration_s: float | None = None
    error_json: str | None = None
    input_json: str | None = None
    context_json: str | None = None


class TransitionRow(BaseModel):
    """Persisted transition row."""

    run_id: str
    seq: int
    step_seq: int
    from_state: str
    to_state: str
    chosen_by: ChosenBy
    router: str | None = None
    at: datetime
