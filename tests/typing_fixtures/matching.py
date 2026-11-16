"""Type-correct fixture: executor and context agree, so mypy must accept it."""

from __future__ import annotations

from statewalk.context import WorkflowContext
from statewalk.interfaces import StateExecutor
from statewalk.machine import StateMachine


class OrderContext(WorkflowContext):
    total: int = 0


class AddOne(StateExecutor[OrderContext]):
    def execute(self, ctx: OrderContext) -> OrderContext:
        return ctx.model_copy(update={"total": ctx.total + 1})


machine: StateMachine[OrderContext] = StateMachine(
    "orders", context_type=OrderContext, start="add"
)
machine.add_state("add", AddOne())
