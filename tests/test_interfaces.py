"""Tests for statewalk.interfaces: abstract executor and router types."""

from __future__ import annotations

import pytest

from statewalk import interfaces
from statewalk.context import WorkflowContext
from statewalk.interfaces import Router, StateExecutor


class CounterContext(WorkflowContext):
    count: int = 0


class IncrementExecutor(StateExecutor[CounterContext]):
    def execute(self, ctx: CounterContext) -> CounterContext:
        return ctx.model_copy(update={"count": ctx.count + 1})


class ThresholdRouter(Router[CounterContext]):
    def route(self, ctx: CounterContext) -> str:
        return "done" if ctx.count >= 1 else "again"


def test_interfaces_module_exports_classes() -> None:
    assert interfaces.StateExecutor is StateExecutor
    assert interfaces.Router is Router


def test_abstract_bases_cannot_be_instantiated() -> None:
    with pytest.raises(TypeError):
        StateExecutor()  # type: ignore[abstract]
    with pytest.raises(TypeError):
        Router()  # type: ignore[abstract]


def test_concrete_executor_runs_against_context_subclass() -> None:
    result = IncrementExecutor().execute(CounterContext(count=2))
    assert isinstance(result, CounterContext)
    assert result.count == 3


def test_concrete_router_returns_state_name() -> None:
    router = ThresholdRouter()
    assert router.route(CounterContext(count=0)) == "again"
    assert router.route(CounterContext(count=5)) == "done"
