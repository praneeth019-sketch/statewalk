"""StateMachine definition: states, validation, fingerprint and the default input merge.

A machine is built with ``add_state`` and ``add_wait``, then checked with ``validate``.
Validation freezes the machine; later mutation raises InvalidMachineError.
"""

from __future__ import annotations

import enum
import hashlib
import json
from collections import deque
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any, Generic, TypeVar

from pydantic import BaseModel, ValidationError

from statewalk.context import WorkflowContext, context_class_name, schema_hash
from statewalk.errors import InvalidMachineError, InvalidResumeInputError
from statewalk.interfaces import Router, StateExecutor

__all__ = ["StateKind", "StateMachine", "StateSpec", "merge_input"]

T = TypeVar("T", bound=WorkflowContext)


class StateKind(str, enum.Enum):
    """Kind of a state: runs an executor, or pauses to wait for input."""

    EXECUTOR = "executor"
    WAIT = "wait"


@dataclass(frozen=True)
class StateSpec:
    """Definition of one state as registered on a machine."""

    name: str
    kind: StateKind
    next: tuple[str, ...]
    executor: StateExecutor[Any] | None
    router: Router[Any] | None
    input_type: type[BaseModel] | None
    merge: Callable[[Any, Any], Any] | None


def merge_input(ctx: T, input: BaseModel) -> T:
    """Default merge: copy same-named fields from ``input`` onto ``ctx``.

    The result is re-validated by a JSON round trip through the type of ``ctx``.
    Raises InvalidResumeInputError when the merged values do not validate.
    """
    ctx_type = type(ctx)
    ctx_fields = ctx_type.model_fields
    updates = {name: getattr(input, name) for name in type(input).model_fields if name in ctx_fields}
    merged = ctx.model_copy(update=updates)
    try:
        return ctx_type.model_validate_json(merged.model_dump_json())
    except ValidationError as exc:
        raise InvalidResumeInputError(
            f"input does not validate into {context_class_name(ctx_type)}: "
            f"{exc.error_count()} error(s)"
        ) from exc


class StateMachine(Generic[T]):
    """A named set of states over a context type, starting at ``start``."""

    def __init__(
        self,
        name: str,
        *,
        context_type: type[T],
        start: str,
        max_steps: int | None = None,
    ) -> None:
        if max_steps is not None and (
            isinstance(max_steps, bool) or not isinstance(max_steps, int) or max_steps < 1
        ):
            raise InvalidMachineError(f"max_steps must be an integer >= 1, got {max_steps!r}")
        self._name = name
        self._context_type = context_type
        self._start = start
        self._max_steps = max_steps
        self._states: list[StateSpec] = []
        self._frozen = False

    # ----- definition -------------------------------------------------------------------

    def add_state(
        self,
        name: str,
        executor: StateExecutor[T],
        *,
        next: Sequence[str] = (),
        router: Router[T] | None = None,
    ) -> None:
        """Register an executor state. ``next`` lists the possible successor names."""
        self._check_mutable()
        self._states.append(
            StateSpec(
                name=name,
                kind=StateKind.EXECUTOR,
                next=_as_next(name, next),
                executor=executor,
                router=router,
                input_type=None,
                merge=None,
            )
        )

    def add_wait(
        self,
        name: str,
        *,
        input_type: type[BaseModel],
        next: Sequence[str] = (),
        router: Router[T] | None = None,
        merge: Callable[[T, BaseModel], T] | None = None,
    ) -> None:
        """Register a wait state that pauses until input of ``input_type`` is supplied.

        Without ``merge`` the default ``merge_input`` is used, which requires every input
        field to match a same-named context field.
        """
        self._check_mutable()
        self._states.append(
            StateSpec(
                name=name,
                kind=StateKind.WAIT,
                next=_as_next(name, next),
                executor=None,
                router=router,
                input_type=input_type,
                merge=merge,
            )
        )

    # ----- accessors --------------------------------------------------------------------

    @property
    def name(self) -> str:
        return self._name

    @property
    def start(self) -> str:
        return self._start

    @property
    def max_steps(self) -> int | None:
        return self._max_steps

    @property
    def context_type(self) -> type[T]:
        return self._context_type

    @property
    def states(self) -> tuple[StateSpec, ...]:
        """All registered states in insertion order."""
        return tuple(self._states)

    def state(self, name: str) -> StateSpec:
        """Return the state registered under ``name``; raise KeyError if absent."""
        for spec in self._states:
            if spec.name == name:
                return spec
        raise KeyError(name)

    @property
    def context_class_name(self) -> str:
        return context_class_name(self._context_type)

    @property
    def schema_hash(self) -> str:
        return schema_hash(self._context_type)

    @property
    def fingerprint(self) -> str:
        """SHA-256 hex digest of the canonical structure of the machine.

        Covers name, start, and each state's name, kind, sorted successors, whether it has
        a router, and the qualified name of its wait input model. Executor and router class
        names, max_steps and schema hashes are excluded. Validates the machine on first use.
        """
        if not self._frozen:
            self.validate()
        states = [
            {
                "name": spec.name,
                "kind": spec.kind.value,
                "next": sorted(spec.next),
                "has_router": spec.router is not None,
                "input_model": (
                    context_class_name(spec.input_type) if spec.input_type is not None else None
                ),
            }
            for spec in sorted(self._states, key=lambda s: s.name)
        ]
        document = {"name": self._name, "start": self._start, "states": states}
        canonical = json.dumps(document, sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(canonical.encode("utf-8")).hexdigest()

    # ----- validation -------------------------------------------------------------------

    def validate(self) -> None:
        """Check the definition and freeze the machine. Raises InvalidMachineError."""
        ctx_type = self._context_type
        if not (isinstance(ctx_type, type) and issubclass(ctx_type, WorkflowContext)):
            raise InvalidMachineError(
                f"context_type must be a WorkflowContext subclass, got {ctx_type!r}"
            )
        schema_hash(ctx_type)  # raises InvalidMachineError if the schema cannot be generated

        names = [spec.name for spec in self._states]
        duplicates = sorted({n for n in names if names.count(n) > 1})
        if duplicates:
            raise InvalidMachineError(f"duplicate state name(s): {', '.join(duplicates)}")
        known = set(names)

        if not self._start:
            raise InvalidMachineError("missing start state: machine has no start state name")
        if self._start not in known:
            raise InvalidMachineError(f"start state {self._start!r} is not defined")

        for spec in self._states:
            self._check_state(spec, known, ctx_type)

        start_spec = self.state(self._start)
        if start_spec.kind is StateKind.WAIT:
            raise InvalidMachineError(
                f"start state {self._start!r} is a wait state; begin the machine with an "
                "executor state that does the initial work"
            )

        reachable = _reachable(self._start, {s.name: s for s in self._states})
        unreachable = sorted(known - reachable)
        if unreachable:
            raise InvalidMachineError(f"unreachable state(s): {', '.join(unreachable)}")

        self._frozen = True

    def _check_state(self, spec: StateSpec, known: set[str], ctx_type: type[WorkflowContext]) -> None:
        if spec.kind is StateKind.EXECUTOR:
            if not isinstance(spec.executor, StateExecutor):
                raise InvalidMachineError(f"state {spec.name!r} has no StateExecutor instance")
        else:
            if not (isinstance(spec.input_type, type) and issubclass(spec.input_type, BaseModel)):
                raise InvalidMachineError(f"wait state {spec.name!r} has no input model")
            if spec.merge is None:
                _check_default_merge(spec, ctx_type)

        for target in spec.next:
            if target not in known:
                raise InvalidMachineError(
                    f"state {spec.name!r} lists unknown next state {target!r}"
                )
        if spec.router is not None:
            if not isinstance(spec.router, Router):
                raise InvalidMachineError(f"state {spec.name!r} has an invalid router")
            if len(spec.next) < 2:
                raise InvalidMachineError(
                    f"state {spec.name!r} has a router but fewer than two next states"
                )
        elif len(spec.next) > 1:
            raise InvalidMachineError(
                f"state {spec.name!r} has {len(spec.next)} next states but no router"
            )

    # ----- internals --------------------------------------------------------------------

    def _check_mutable(self) -> None:
        if self._frozen:
            raise InvalidMachineError(
                f"machine {self._name!r} is frozen after validate(); cannot add states"
            )


def _as_next(state_name: str, next_names: Sequence[str]) -> tuple[str, ...]:
    if isinstance(next_names, str):
        raise InvalidMachineError(
            f"state {state_name!r}: next must be a sequence of state names, not a string"
        )
    return tuple(next_names)


def _reachable(start: str, specs: dict[str, StateSpec]) -> set[str]:
    seen: set[str] = {start}
    queue: deque[str] = deque([start])
    while queue:
        current = queue.popleft()
        for target in specs[current].next:
            if target not in seen:
                seen.add(target)
                queue.append(target)
    return seen


def _check_default_merge(spec: StateSpec, ctx_type: type[WorkflowContext]) -> None:
    """Every input field must name a context field whose annotation it equals or subclasses."""
    assert spec.input_type is not None
    ctx_fields = ctx_type.model_fields
    for field_name, field_info in spec.input_type.model_fields.items():
        if field_name not in ctx_fields:
            raise InvalidMachineError(
                f"wait state {spec.name!r}: input field {field_name!r} has no context field of "
                f"the same name in {context_class_name(ctx_type)}; supply a custom merge"
            )
        input_ann = field_info.annotation
        ctx_ann = ctx_fields[field_name].annotation
        if input_ann == ctx_ann:
            continue
        if isinstance(input_ann, type) and isinstance(ctx_ann, type) and issubclass(input_ann, ctx_ann):
            continue
        raise InvalidMachineError(
            f"wait state {spec.name!r}: input field {field_name!r} has type {input_ann!r}, "
            f"which is not compatible with context field type {ctx_ann!r}; supply a custom merge"
        )
