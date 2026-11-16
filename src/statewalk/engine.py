"""Runner: starts runs, drives them through a StateMachine and answers inspection queries.

Each state is one step: the executor runs on a copy of the context, the result is
re-validated, the next state is chosen, and a single compare-and-set commit records the
step, the transition and the new run position (DES-015, DES-014). A failed state commits an
error step and leaves the last committed context in place (DES-005).
"""

from __future__ import annotations

import json
import logging
import re
import time
import uuid
from collections.abc import Callable, Mapping
from dataclasses import asdict, dataclass
from datetime import datetime, timedelta, timezone
from typing import Any, Generic, TypeVar

import pydantic
from pydantic import BaseModel

from statewalk.context import WorkflowContext, context_class_name, dump_context, restore_context
from statewalk.errors import (
    ConflictError,
    ContextVersionError,
    DefinitionMismatchError,
    InvalidResumeInputError,
    InvalidRunIdError,
    LeaseLostError,
    MaxStepsExceeded,
    RunBusyError,
    RunNotFoundError,
    RunNotResumableError,
    StatewalkError,
)
from statewalk.machine import StateKind, StateMachine, StateSpec, merge_input
from statewalk.records import (
    ChosenBy,
    ErrorInfo,
    NewStep,
    NewTransition,
    RunHistory,
    RunInfo,
    RunResult,
    RunRow,
    RunStatus,
    RunUpdate,
    StepKind,
    StepRecord,
    Transition,
)
from statewalk.store.base import Store

__all__ = ["Runner"]

T = TypeVar("T", bound=WorkflowContext)

logger = logging.getLogger("statewalk")

_RUN_ID_PATTERN = re.compile(r"[A-Za-z0-9][A-Za-z0-9._:-]*")
_MAX_RUN_ID_LENGTH = 128


def _utc_now() -> datetime:
    return datetime.now(timezone.utc)


def _check_run_id(run_id: object) -> None:
    if (
        not isinstance(run_id, str)
        or not 1 <= len(run_id) <= _MAX_RUN_ID_LENGTH
        or _RUN_ID_PATTERN.fullmatch(run_id) is None
    ):
        raise InvalidRunIdError(
            f"invalid run id {run_id!r}: must be 1 to {_MAX_RUN_ID_LENGTH} characters matching "
            "^[A-Za-z0-9][A-Za-z0-9._:-]*$"
        )


@dataclass(frozen=True)
class _Stamp:
    """Context and environment fields stamped on every row update."""

    context_class: str
    context_version: int
    context_schema_hash: str
    pydantic_version: str


class Runner(Generic[T]):
    """Runs and inspects workflows defined by one StateMachine, persisted in one Store."""

    def __init__(
        self,
        machine: StateMachine[T],
        store: Store,
        *,
        lease_duration: timedelta = timedelta(hours=1),
        clock: Callable[[], datetime] = _utc_now,
    ) -> None:
        if not isinstance(lease_duration, timedelta) or lease_duration <= timedelta(0):
            raise ValueError(f"lease_duration must be a positive timedelta, got {lease_duration!r}")
        machine.validate()
        self._machine = machine
        self._store = store
        self._lease_duration = lease_duration
        self._clock = clock
        # Test-only seam (AC-017): called by resume after the run row is read. Always None here.
        self._after_read_hook: Callable[[RunRow], None] | None = None

    # ----- public API -------------------------------------------------------------------

    def run(self, run_id: str, context: T) -> RunResult[T]:
        """Create a run at the machine's start state and drive it until it stops."""
        _check_run_id(run_id)
        ctx_type = self._machine.context_type
        if not isinstance(context, ctx_type):
            raise TypeError(
                f"context must be an instance of {context_class_name(ctx_type)}, "
                f"got {type(context).__qualname__}"
            )
        stamp = self._stamp()
        context_json = dump_context(context)
        now = self._clock()
        row = RunRow(
            run_id=run_id,
            machine_name=self._machine.name,
            machine_fingerprint=self._machine.fingerprint,
            context_class=stamp.context_class,
            context_version=stamp.context_version,
            context_schema_hash=stamp.context_schema_hash,
            pydantic_version=stamp.pydantic_version,
            status=RunStatus.RUNNING,
            position=self._machine.start,
            context_json=context_json,
            step_count=0,
            revision=0,
            lease_owner=uuid.uuid4().hex,
            lease_expires_at=now + self._lease_duration,
            error_json=None,
            created_at=now,
            updated_at=now,
        )
        self._store.create_run(row)
        logger.info("run %s created at state %s", run_id, self._machine.start)
        return self._drive(row, context)

    def get_run(self, run_id: str) -> RunInfo:
        """Return the status and bookkeeping of one run of this machine."""
        return self._info(self._owned_row(run_id))

    def list_runs(self, status: RunStatus | None = None) -> list[RunInfo]:
        """Return the runs of this machine, optionally filtered by status."""
        rows = self._store.list_runs(status=status, machine_name=self._machine.name)
        return [self._info(row) for row in rows]

    def history(self, run_id: str, *, typed: bool = True) -> RunHistory:
        """Return the steps and transitions of one run in ascending seq order.

        With ``typed=True`` each step's context is validated as the machine's context class;
        with ``typed=False`` it is returned as a plain dict.
        """
        self._owned_row(run_id)
        step_rows, transition_rows = self._store.get_history(run_id)
        ctx_type = self._machine.context_type
        steps = [
            StepRecord(
                seq=row.seq,
                kind=row.kind,
                state=row.state,
                started_at=row.started_at,
                ended_at=row.ended_at,
                duration_s=row.duration_s,
                error=(
                    None
                    if row.error_json is None
                    else ErrorInfo.model_validate_json(row.error_json)
                ),
                input=None if row.input_json is None else json.loads(row.input_json),
                context=_decode_snapshot(ctx_type, row.context_json, typed=typed),
            )
            for row in step_rows
        ]
        transitions = [
            Transition.model_validate(row.model_dump(exclude={"run_id"})) for row in transition_rows
        ]
        return RunHistory(steps=steps, transitions=transitions)

    def resume(
        self,
        run_id: str,
        input: BaseModel | Mapping[str, Any] | None = None,
        *,
        force: bool = False,
    ) -> RunResult[T]:
        """Resume a waiting, failed or interrupted run and drive it until it stops.

        A run at a wait state needs ``input``: an instance of the state's input model or a
        mapping validated against it. A failed or interrupted executor state takes no input
        and runs again. A running run is taken over only when its lease has expired (or is
        null), or always with ``force=True``. Every check and all input validation happen
        before the first write (WF-02); a refused resume leaves the stored run unchanged.
        """
        row = self._owned_row(run_id)
        if self._after_read_hook is not None:
            # Test-only seam (AC-017): lets a test interleave another writer after the read.
            # Always None in production.
            self._after_read_hook(row)
        if row.status is RunStatus.COMPLETED:
            raise RunNotResumableError(f"run {run_id!r} has completed and cannot be resumed")
        if row.status is RunStatus.RUNNING and not force and not _lease_expired(row, self._clock()):
            raise RunBusyError(
                f"run {run_id!r} is leased until {row.lease_expires_at}; resume after the lease "
                "expires or pass force=True"
            )
        self._check_definition(row)
        self._check_context_version(row)
        ctx = restore_context(self._machine.context_type, row.context_json)
        if row.position is None:
            raise StatewalkError(f"run {run_id!r} is {row.status.value} without a position")
        spec = self._machine.state(row.position)
        if spec.kind is StateKind.WAIT and row.status in (RunStatus.WAITING, RunStatus.FAILED):
            return self._resume_wait(row, ctx, spec, input)
        if spec.kind is StateKind.EXECUTOR and row.status in (RunStatus.FAILED, RunStatus.RUNNING):
            return self._resume_executor(row, ctx, input)
        raise StatewalkError(
            f"run {run_id!r} is {row.status.value} at {spec.kind.value} state {spec.name!r} "
            "and cannot be resumed"
        )

    # ----- drive loop -------------------------------------------------------------------

    def _drive(self, row: RunRow, ctx: T) -> RunResult[T]:
        """Drive a run whose lease the caller already holds until it stops.

        ``row`` is the latest committed row and ``ctx`` is the context it stores.
        """
        ctx_type = self._machine.context_type
        stamp = self._stamp()
        while True:
            if row.position is None:
                raise StatewalkError(f"run {row.run_id!r} is running without a position")
            spec = self._machine.state(row.position)
            if spec.executor is None:
                raise StatewalkError(f"run {row.run_id!r} is running at wait state {spec.name!r}")

            max_steps = self._machine.max_steps
            if max_steps is not None and row.step_count >= max_steps:
                now = self._clock()
                return self._fail(
                    row,
                    MaxStepsExceeded(
                        f"step cap of {max_steps} reached before state {spec.name!r} started"
                    ),
                    ctx=ctx,
                    state=spec.name,
                    started=now,
                    ended=now,
                    duration_s=0.0,
                    counts_as_step=False,
                    stamp=stamp,
                )

            started = self._clock()
            t0 = time.monotonic()
            try:
                out = spec.executor.execute(ctx.model_copy(deep=True))
                if not isinstance(out, ctx_type):
                    raise TypeError(
                        f"state {spec.name!r} returned {type(out).__qualname__}, "
                        f"expected {context_class_name(ctx_type)}"
                    )
                out = ctx_type.model_validate_json(out.model_dump_json())
                out_json = dump_context(out)
                target = self._choose(spec, out)
            except Exception as exc:  # noqa: BLE001 - every state failure is captured (DES-005)
                return self._fail(
                    row,
                    exc,
                    ctx=ctx,
                    state=spec.name,
                    started=started,
                    ended=self._clock(),
                    duration_s=time.monotonic() - t0,
                    counts_as_step=True,
                    stamp=stamp,
                )
            except BaseException:
                self._release_lease(row, stamp)
                raise

            ended = self._clock()
            steps = [
                NewStep(
                    step_index=0,
                    kind=StepKind.EXECUTOR,
                    state=spec.name,
                    started_at=started,
                    ended_at=ended,
                    duration_s=time.monotonic() - t0,
                    context_json=out_json,
                )
            ]
            transitions: list[NewTransition] = []
            if target is not None:
                transitions.append(
                    NewTransition(
                        step_index=0,
                        from_state=spec.name,
                        to_state=target,
                        chosen_by=ChosenBy.STATIC if spec.router is None else ChosenBy.ROUTER,
                        router=None if spec.router is None else type(spec.router).__qualname__,
                        at=ended,
                    )
                )

            common: dict[str, Any] = {
                "context_json": out_json,
                "step_count": row.step_count + 1,
                "error_json": None,
                "updated_at": self._clock(),
                **asdict(stamp),
            }
            if target is None:
                update = RunUpdate(
                    status=RunStatus.COMPLETED,
                    position=None,
                    lease_owner=None,
                    lease_expires_at=None,
                    **common,
                )
            elif self._machine.state(target).kind is StateKind.WAIT:
                steps.append(
                    NewStep(
                        step_index=1,
                        kind=StepKind.WAIT,
                        state=target,
                        started_at=ended,
                        ended_at=ended,
                        duration_s=0.0,
                        context_json=out_json,
                    )
                )
                update = RunUpdate(
                    status=RunStatus.WAITING,
                    position=target,
                    lease_owner=None,
                    lease_expires_at=None,
                    **common,
                )
            else:
                update = RunUpdate(
                    status=RunStatus.RUNNING,
                    position=target,
                    lease_owner=row.lease_owner,
                    lease_expires_at=row.lease_expires_at,
                    **common,
                )

            row = self._commit(row, update, steps, transitions)
            ctx = out
            logger.info(
                "run %s state %s finished in %.3fs; next %s; status %s",
                row.run_id,
                spec.name,
                time.monotonic() - t0,
                target if target is not None else "none",
                row.status.value,
            )
            if row.status is not RunStatus.RUNNING:
                return self._result(row, ctx, last_state=spec.name)

    def _choose(self, spec: StateSpec, out: WorkflowContext) -> str | None:
        """Return the next state name, or None when the state is terminal."""
        if not spec.next:
            return None
        if spec.router is None:
            return spec.next[0]
        router_name = type(spec.router).__qualname__
        target = spec.router.route(out.model_copy(deep=True))
        if not isinstance(target, str) or target not in spec.next:
            raise ValueError(
                f"router {router_name} of state {spec.name!r} returned undeclared target "
                f"{target!r}; declared next states: {', '.join(spec.next)}"
            )
        return target

    def _fail(
        self,
        row: RunRow,
        exc: BaseException,
        *,
        ctx: T,
        state: str,
        started: datetime,
        ended: datetime,
        duration_s: float,
        counts_as_step: bool,
        stamp: _Stamp,
    ) -> RunResult[T]:
        """Commit a failed run in one write. The snapshot is the last committed context."""
        info = ErrorInfo.from_exception(exc)
        error_json = info.model_dump_json()
        step = NewStep(
            step_index=0,
            kind=StepKind.EXECUTOR,
            state=state,
            started_at=started,
            ended_at=ended,
            duration_s=duration_s,
            error_json=error_json,
            context_json=row.context_json,
        )
        update = RunUpdate(
            status=RunStatus.FAILED,
            position=row.position,
            context_json=row.context_json,
            step_count=row.step_count + (1 if counts_as_step else 0),
            lease_owner=None,
            lease_expires_at=None,
            error_json=error_json,
            updated_at=self._clock(),
            **asdict(stamp),
        )
        new_row = self._commit(row, update, [step], [])
        logger.error("run %s failed in state %s: %s", row.run_id, state, info.type)
        return self._result(new_row, ctx, last_state=state, error=info)

    def _release_lease(self, row: RunRow, stamp: _Stamp) -> None:
        """Best-effort: clear the lease after a BaseException, then let it propagate."""
        update = RunUpdate(
            status=RunStatus.RUNNING,
            position=row.position,
            context_json=row.context_json,
            step_count=row.step_count,
            lease_owner=None,
            lease_expires_at=None,
            error_json=None,
            updated_at=self._clock(),
            **asdict(stamp),
        )
        try:
            self._store.commit(row.run_id, expected_revision=row.revision, update=update)
        except Exception:  # noqa: BLE001 - best effort; the original interrupt propagates
            logger.warning("run %s: could not clear lease after interruption", row.run_id)

    def _commit(
        self,
        row: RunRow,
        update: RunUpdate,
        steps: list[NewStep],
        transitions: list[NewTransition],
    ) -> RunRow:
        """Commit against the revision the caller read; a stale revision means lease lost."""
        try:
            return self._store.commit(
                row.run_id,
                expected_revision=row.revision,
                update=update,
                steps=steps,
                transitions=transitions,
            )
        except ConflictError as exc:
            raise LeaseLostError(
                f"run {row.run_id!r}: lease lost; another writer changed the run"
            ) from exc

    # ----- resume -----------------------------------------------------------------------

    def _check_definition(self, row: RunRow) -> None:
        if row.machine_fingerprint != self._machine.fingerprint:
            raise DefinitionMismatchError(
                f"run {row.run_id!r} was created by a different definition of machine "
                f"{self._machine.name!r}: states, edges or wait input models changed"
            )
        if row.context_class != self._machine.context_class_name:
            raise DefinitionMismatchError(
                f"run {row.run_id!r} stores context class {row.context_class!r}, but the "
                f"machine uses {self._machine.context_class_name!r}"
            )

    def _check_context_version(self, row: RunRow) -> None:
        """Enforce DES-003 with the Pydantic-version amendment."""
        ctx_type = self._machine.context_type
        cls_name = self._machine.context_class_name
        if row.context_version != ctx_type.schema_version:
            raise ContextVersionError(
                f"run {row.run_id!r} stores {cls_name} schema_version {row.context_version}, "
                f"but the current class has schema_version {ctx_type.schema_version}; "
                "statewalk has no migrations, so restore the matching code"
            )
        if row.context_schema_hash == self._machine.schema_hash:
            return
        if row.pydantic_version != pydantic.VERSION:
            logger.warning(
                "run %s: schema of %s changed and Pydantic changed from %s to %s; resuming "
                "because the stored context must still validate",
                row.run_id,
                cls_name,
                row.pydantic_version,
                pydantic.VERSION,
            )
            return
        raise ContextVersionError(
            f"run {row.run_id!r}: the schema of {cls_name} changed but schema_version is still "
            f"{ctx_type.schema_version}; bump schema_version on the context class"
        )

    def _resume_executor(self, row: RunRow, ctx: T, supplied: object) -> RunResult[T]:
        """Claim a failed or interrupted executor state and drive it again."""
        if supplied is not None:
            raise InvalidResumeInputError(
                f"run {row.run_id!r} is at executor state {row.position!r}; resume takes no input"
            )
        now = self._clock()
        update = RunUpdate(
            status=RunStatus.RUNNING,
            position=row.position,
            context_json=row.context_json,
            step_count=row.step_count,
            lease_owner=uuid.uuid4().hex,
            lease_expires_at=now + self._lease_duration,
            error_json=None,
            updated_at=now,
            **asdict(self._stamp()),
        )
        claimed = self._commit_resume(row, update, [], [])
        logger.info("run %s resumed at state %s", row.run_id, row.position)
        return self._drive(claimed, ctx)

    def _resume_wait(self, row: RunRow, ctx: T, spec: StateSpec, supplied: object) -> RunResult[T]:
        """Accept input at a wait state, merge it, route, and commit once (DES-015)."""
        validated = _validate_input(spec, supplied)
        merged = self._merge(spec, ctx, validated)
        accepted = self._clock()
        stamp = self._stamp()
        input_json = validated.model_dump_json()
        try:
            target = self._choose(spec, merged)
        except Exception as exc:  # noqa: BLE001 - a router failure fails the wait state (DES-015)
            return self._fail_at_wait(row, ctx, spec, exc, input_json, accepted, stamp)

        out_json = dump_context(merged)
        steps = [
            NewStep(
                step_index=0,
                kind=StepKind.RESUME,
                state=spec.name,
                started_at=accepted,
                ended_at=accepted,
                duration_s=0.0,
                input_json=input_json,
                context_json=out_json,
            )
        ]
        transitions: list[NewTransition] = []
        if target is not None:
            transitions.append(
                NewTransition(
                    step_index=0,
                    from_state=spec.name,
                    to_state=target,
                    chosen_by=ChosenBy.STATIC if spec.router is None else ChosenBy.ROUTER,
                    router=None if spec.router is None else type(spec.router).__qualname__,
                    at=accepted,
                )
            )

        status: RunStatus
        lease_owner: str | None = None
        lease_expires_at: datetime | None = None
        if target is None:
            status = RunStatus.COMPLETED
            position: str | None = None
        elif self._machine.state(target).kind is StateKind.WAIT:
            steps.append(
                NewStep(
                    step_index=1,
                    kind=StepKind.WAIT,
                    state=target,
                    started_at=accepted,
                    ended_at=accepted,
                    duration_s=0.0,
                    context_json=out_json,
                )
            )
            status = RunStatus.WAITING
            position = target
        else:
            # The drive loop continues under a fresh lease taken in this same commit.
            status = RunStatus.RUNNING
            position = target
            lease_owner = uuid.uuid4().hex
            lease_expires_at = accepted + self._lease_duration

        update = RunUpdate(
            status=status,
            position=position,
            context_json=out_json,
            step_count=row.step_count,
            lease_owner=lease_owner,
            lease_expires_at=lease_expires_at,
            error_json=None,
            updated_at=self._clock(),
            **asdict(stamp),
        )
        new_row = self._commit_resume(row, update, steps, transitions)
        logger.info(
            "run %s resumed at wait state %s; next %s; status %s",
            row.run_id,
            spec.name,
            target if target is not None else "none",
            new_row.status.value,
        )
        if new_row.status is RunStatus.RUNNING:
            return self._drive(new_row, merged)
        return self._result(new_row, merged, last_state=spec.name)

    def _fail_at_wait(
        self,
        row: RunRow,
        ctx: T,
        spec: StateSpec,
        exc: BaseException,
        input_json: str,
        accepted: datetime,
        stamp: _Stamp,
    ) -> RunResult[T]:
        """Commit a router failure at a wait state; the context stays the last good one."""
        info = ErrorInfo.from_exception(exc)
        error_json = info.model_dump_json()
        step = NewStep(
            step_index=0,
            kind=StepKind.RESUME,
            state=spec.name,
            started_at=accepted,
            ended_at=accepted,
            duration_s=0.0,
            error_json=error_json,
            input_json=input_json,
            context_json=row.context_json,
        )
        update = RunUpdate(
            status=RunStatus.FAILED,
            position=spec.name,
            context_json=row.context_json,
            step_count=row.step_count,
            lease_owner=None,
            lease_expires_at=None,
            error_json=error_json,
            updated_at=self._clock(),
            **asdict(stamp),
        )
        new_row = self._commit_resume(row, update, [step], [])
        logger.error("run %s failed at wait state %s: %s", row.run_id, spec.name, info.type)
        return self._result(new_row, ctx, last_state=spec.name, error=info)

    def _merge(self, spec: StateSpec, ctx: T, validated: BaseModel) -> T:
        """Apply the state's merge and re-validate the result (WF-02)."""
        ctx_type = self._machine.context_type
        merge: Callable[[Any, Any], Any] = spec.merge if spec.merge is not None else merge_input
        try:
            merged = merge(ctx, validated)
        except StatewalkError:
            raise
        except Exception as exc:
            raise InvalidResumeInputError(
                f"merge for wait state {spec.name!r} failed: {type(exc).__qualname__}"
            ) from exc
        if not isinstance(merged, ctx_type):
            raise InvalidResumeInputError(
                f"merge for wait state {spec.name!r} returned {type(merged).__qualname__}, "
                f"expected {context_class_name(ctx_type)}"
            )
        try:
            return ctx_type.model_validate_json(merged.model_dump_json())
        except Exception as exc:
            raise InvalidResumeInputError(
                f"merged context for wait state {spec.name!r} does not validate as "
                f"{context_class_name(ctx_type)}"
            ) from exc

    def _commit_resume(
        self,
        row: RunRow,
        update: RunUpdate,
        steps: list[NewStep],
        transitions: list[NewTransition],
    ) -> RunRow:
        """Commit a resume against the revision it read; a stale revision means another winner."""
        try:
            return self._store.commit(
                row.run_id,
                expected_revision=row.revision,
                update=update,
                steps=steps,
                transitions=transitions,
            )
        except ConflictError as exc:
            raise RunBusyError(
                f"run {row.run_id!r}: another resume or writer changed the run first"
            ) from exc

    # ----- helpers ----------------------------------------------------------------------

    def _stamp(self) -> _Stamp:
        ctx_type = self._machine.context_type
        return _Stamp(
            context_class=self._machine.context_class_name,
            context_version=ctx_type.schema_version,
            context_schema_hash=self._machine.schema_hash,
            pydantic_version=pydantic.VERSION,
        )

    def _result(
        self,
        row: RunRow,
        ctx: T,
        *,
        last_state: str,
        error: ErrorInfo | None = None,
    ) -> RunResult[T]:
        return RunResult[T](
            run_id=row.run_id,
            status=row.status,
            context=ctx,
            position=row.position,
            error=error,
            expects=self._expects(row),
        )

    def _expects(self, row: RunRow) -> str | None:
        if row.status is not RunStatus.WAITING or row.position is None:
            return None
        try:
            spec = self._machine.state(row.position)
        except KeyError:
            return None
        if spec.input_type is None:
            return None
        return context_class_name(spec.input_type)

    def _owned_row(self, run_id: str) -> RunRow:
        row = self._store.get_run(run_id)
        if row is None or row.machine_name != self._machine.name:
            raise RunNotFoundError(f"no run with id {run_id!r} for machine {self._machine.name!r}")
        return row

    def _info(self, row: RunRow) -> RunInfo:
        return RunInfo(
            run_id=row.run_id,
            status=row.status,
            position=row.position,
            expects=self._expects(row),
            error=None if row.error_json is None else ErrorInfo.model_validate_json(row.error_json),
            step_count=row.step_count,
            lease_owner=row.lease_owner,
            lease_expires_at=row.lease_expires_at,
            fingerprint_matches=row.machine_fingerprint == self._machine.fingerprint,
            revision=row.revision,
        )


def _lease_expired(row: RunRow, now: datetime) -> bool:
    """A null lease counts as expired (DES-001)."""
    return row.lease_expires_at is None or now >= row.lease_expires_at


def _validate_input(spec: StateSpec, supplied: object) -> BaseModel:
    """Validate resume input against the wait state's model; no writes happen here (DES-004)."""
    model = spec.input_type
    if model is None:
        raise StatewalkError(f"wait state {spec.name!r} has no input model")
    expected = context_class_name(model)
    if supplied is None:
        raise InvalidResumeInputError(f"wait state {spec.name!r} needs input of {expected}")
    try:
        if isinstance(supplied, BaseModel):
            if not isinstance(supplied, model):
                raise InvalidResumeInputError(
                    f"input for wait state {spec.name!r} must be {expected}, "
                    f"got {type(supplied).__qualname__}"
                )
            return model.model_validate_json(supplied.model_dump_json())
        if isinstance(supplied, Mapping):
            allowed = set(model.model_fields) | {
                field.alias for field in model.model_fields.values() if field.alias
            }
            unexpected = sorted(str(key) for key in supplied if key not in allowed)
            if unexpected:
                raise InvalidResumeInputError(
                    f"input for wait state {spec.name!r} has unexpected field(s): "
                    f"{', '.join(unexpected)}"
                )
            return model.model_validate(dict(supplied))
    except pydantic.ValidationError as exc:
        raise InvalidResumeInputError(
            f"input for wait state {spec.name!r} does not validate as {expected}: "
            f"{exc.error_count()} error(s)"
        ) from exc
    raise InvalidResumeInputError(
        f"input for wait state {spec.name!r} must be a {expected} or a mapping, "
        f"got {type(supplied).__qualname__}"
    )


def _decode_snapshot(ctx_type: type[T], context_json: str | None, *, typed: bool) -> Any:
    if context_json is None:
        return None
    if typed:
        return restore_context(ctx_type, context_json)
    return json.loads(context_json)
