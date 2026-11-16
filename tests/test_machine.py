"""StateMachine definition, validation, fingerprint and default input merge."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import pytest
from pydantic import BaseModel, Field

from statewalk.context import WorkflowContext
from statewalk.errors import InvalidMachineError, InvalidResumeInputError
from statewalk.interfaces import Router, StateExecutor
from statewalk.machine import StateMachine, merge_input


class Ctx(WorkflowContext):
    count: int = 0
    label: str = ""


class Base(BaseModel):
    value: int = 0


class Sub(Base):
    extra: str = ""


class Holder(WorkflowContext):
    inner: Base = Base()


class Nonneg(WorkflowContext):
    count: int = Field(default=0, ge=0)


class BadSchema(WorkflowContext):
    hook: Callable[[], int] | None = None


class Input(BaseModel):
    label: str


class OtherInput(BaseModel):
    label: str


class ApproveInput(BaseModel):
    count: int


class Noop(StateExecutor[Ctx]):
    def execute(self, ctx: Ctx) -> Ctx:
        return ctx


class NoopB(StateExecutor[Ctx]):
    def execute(self, ctx: Ctx) -> Ctx:
        return ctx


class FirstRouter(Router[Ctx]):
    def route(self, ctx: Ctx) -> str:
        return "b"


def _linear(name: str = "m", max_steps: int | None = None) -> StateMachine[Ctx]:
    m: StateMachine[Ctx] = StateMachine(name, context_type=Ctx, start="a", max_steps=max_steps)
    m.add_state("a", Noop(), next=["b"])
    m.add_state("b", Noop())
    return m


def _invalid_cases() -> list[Any]:
    def missing_start() -> StateMachine[Ctx]:
        m: StateMachine[Ctx] = StateMachine("m", context_type=Ctx, start="")
        m.add_state("a", Noop())
        return m

    def undefined_start() -> StateMachine[Ctx]:
        m: StateMachine[Ctx] = StateMachine("m", context_type=Ctx, start="zzz")
        m.add_state("a", Noop())
        return m

    def wait_start() -> StateMachine[Ctx]:
        m: StateMachine[Ctx] = StateMachine("m", context_type=Ctx, start="w")
        m.add_wait("w", input_type=Input)
        return m

    def unknown_next() -> StateMachine[Ctx]:
        m: StateMachine[Ctx] = StateMachine("m", context_type=Ctx, start="a")
        m.add_state("a", Noop(), next=["ghost"])
        return m

    def multi_next_no_router() -> StateMachine[Ctx]:
        m: StateMachine[Ctx] = StateMachine("m", context_type=Ctx, start="a")
        m.add_state("a", Noop(), next=["b", "c"])
        m.add_state("b", Noop())
        m.add_state("c", Noop())
        return m

    def router_one_next() -> StateMachine[Ctx]:
        m: StateMachine[Ctx] = StateMachine("m", context_type=Ctx, start="a")
        m.add_state("a", Noop(), next=["b"], router=FirstRouter())
        m.add_state("b", Noop())
        return m

    def unreachable() -> StateMachine[Ctx]:
        m = _linear()
        m.add_state("island", Noop())
        return m

    def wait_without_model() -> StateMachine[Ctx]:
        m: StateMachine[Ctx] = StateMachine("m", context_type=Ctx, start="a")
        m.add_state("a", Noop(), next=["w"])
        m.add_wait("w", input_type=None)  # type: ignore[arg-type]
        return m

    def merge_type_mismatch() -> StateMachine[Ctx]:
        class BadTypeInput(BaseModel):
            count: str

        m: StateMachine[Ctx] = StateMachine("m", context_type=Ctx, start="a")
        m.add_state("a", Noop(), next=["w"])
        m.add_wait("w", input_type=BadTypeInput)
        return m

    def merge_unknown_field() -> StateMachine[Ctx]:
        class ExtraInput(BaseModel):
            missing: str

        m: StateMachine[Ctx] = StateMachine("m", context_type=Ctx, start="a")
        m.add_state("a", Noop(), next=["w"])
        m.add_wait("w", input_type=ExtraInput)
        return m

    def duplicate_names() -> StateMachine[Ctx]:
        m: StateMachine[Ctx] = StateMachine("m", context_type=Ctx, start="a")
        m.add_state("a", Noop())
        m.add_state("a", NoopB())
        return m

    def bad_schema() -> StateMachine[Any]:
        m: StateMachine[Any] = StateMachine("m", context_type=BadSchema, start="a")
        m.add_state("a", Noop())  # type: ignore[arg-type]
        return m

    return [
        pytest.param(missing_start, "missing start", id="missing-start"),
        pytest.param(undefined_start, "start state 'zzz' is not defined", id="undefined-start"),
        pytest.param(wait_start, "is a wait state", id="wait-start"),
        pytest.param(unknown_next, "unknown next state 'ghost'", id="unknown-next"),
        pytest.param(multi_next_no_router, "no router", id="multi-next-no-router"),
        pytest.param(router_one_next, "fewer than two", id="router-one-next"),
        pytest.param(unreachable, "unreachable state.*island", id="unreachable"),
        pytest.param(wait_without_model, "no input model", id="wait-no-model"),
        pytest.param(merge_type_mismatch, "not compatible", id="merge-type-mismatch"),
        pytest.param(merge_unknown_field, "no context field", id="merge-unknown-field"),
        pytest.param(duplicate_names, "duplicate state name", id="duplicate-names"),
        pytest.param(bad_schema, "could not generate JSON schema", id="bad-schema"),
    ]


@pytest.mark.ac("AC-004")
@pytest.mark.parametrize(("build", "fragment"), _invalid_cases())
def test_invalid_machine_rejected_at_validate(build: Callable[[], Any], fragment: str) -> None:
    machine = build()
    with pytest.raises(InvalidMachineError, match=fragment):
        machine.validate()


@pytest.mark.ac("AC-004")
def test_valid_machine_accepted_and_frozen() -> None:
    m: StateMachine[Ctx] = StateMachine("m", context_type=Ctx, start="a", max_steps=5)
    m.add_state("a", Noop(), next=["w", "b"], router=FirstRouter())
    m.add_wait("w", input_type=Input, next=["b"])
    m.add_state("b", Noop())
    m.validate()
    with pytest.raises(InvalidMachineError, match="frozen"):
        m.add_state("c", Noop())
    assert m.state("w").kind.value == "wait"
    assert m.max_steps == 5
    assert m.context_class_name.endswith("Ctx")
    assert len(m.schema_hash) == 64


@pytest.mark.ac("AC-004")
def test_max_steps_must_be_at_least_one() -> None:
    with pytest.raises(InvalidMachineError, match="max_steps"):
        StateMachine("m", context_type=Ctx, start="a", max_steps=0)


@pytest.mark.ac("AC-004")
def test_next_as_plain_string_rejected() -> None:
    m: StateMachine[Ctx] = StateMachine("m", context_type=Ctx, start="a")
    with pytest.raises(InvalidMachineError, match="not a string"):
        m.add_state("a", Noop(), next="b")  # type: ignore[arg-type]


@pytest.mark.ac("AC-004")
def test_custom_merge_bypasses_compatibility_check() -> None:
    class Odd(BaseModel):
        count: str

    def merge(ctx: Ctx, _input: BaseModel) -> Ctx:
        return ctx

    m: StateMachine[Ctx] = StateMachine("m", context_type=Ctx, start="a")
    m.add_state("a", Noop(), next=["w"])
    m.add_wait("w", input_type=Odd, merge=merge)
    m.validate()


@pytest.mark.ac("AC-004")
def test_subclass_annotation_accepted_by_default_merge() -> None:
    m: StateMachine[Holder] = StateMachine("m", context_type=Holder, start="a")

    class ExecH(StateExecutor[Holder]):
        def execute(self, ctx: Holder) -> Holder:
            return ctx

    class SubInput(BaseModel):
        inner: Sub

    m.add_state("a", ExecH(), next=["w"])
    m.add_wait("w", input_type=SubInput)
    m.validate()


def test_fingerprint_stable_for_identical_definitions() -> None:
    assert _linear().fingerprint == _linear().fingerprint
    assert len(_linear().fingerprint) == 64


def test_fingerprint_changes_on_state_rename() -> None:
    m = _linear()
    renamed: StateMachine[Ctx] = StateMachine("m", context_type=Ctx, start="a")
    renamed.add_state("a", Noop(), next=["c"])
    renamed.add_state("c", Noop())
    assert m.fingerprint != renamed.fingerprint


def test_fingerprint_changes_on_machine_rename() -> None:
    assert _linear("m").fingerprint != _linear("other").fingerprint


def test_fingerprint_changes_on_edge_change() -> None:
    base = _linear()
    m: StateMachine[Ctx] = StateMachine("m", context_type=Ctx, start="a")
    m.add_state("a", Noop(), next=["b", "c"], router=FirstRouter())
    m.add_state("b", Noop())
    m.add_state("c", Noop())
    assert base.fingerprint != m.fingerprint


def test_fingerprint_changes_on_wait_model_name() -> None:
    def build(model: type[BaseModel]) -> StateMachine[Ctx]:
        m: StateMachine[Ctx] = StateMachine("m", context_type=Ctx, start="a")
        m.add_state("a", Noop(), next=["w"])
        m.add_wait("w", input_type=model)
        return m

    assert build(Input).fingerprint != build(OtherInput).fingerprint


def test_fingerprint_ignores_executor_class_swap() -> None:
    m1: StateMachine[Ctx] = StateMachine("m", context_type=Ctx, start="a")
    m1.add_state("a", Noop())
    m2: StateMachine[Ctx] = StateMachine("m", context_type=Ctx, start="a")
    m2.add_state("a", NoopB())
    assert m1.fingerprint == m2.fingerprint


def test_fingerprint_ignores_max_steps() -> None:
    assert _linear(max_steps=None).fingerprint == _linear(max_steps=7).fingerprint


def test_merge_input_copies_same_named_fields() -> None:
    merged = merge_input(Ctx(count=3, label="old"), Input(label="new"))
    assert merged == Ctx(count=3, label="new")


def test_merge_input_revalidates_result() -> None:
    with pytest.raises(InvalidResumeInputError, match="does not validate"):
        merge_input(Nonneg(count=1), ApproveInput(count=-1))


def test_state_lookup_unknown_raises_key_error() -> None:
    with pytest.raises(KeyError):
        _linear().state("nope")
