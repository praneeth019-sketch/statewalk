"""Deliberately mistyped fixture: the executor works on a different context type.

mypy must reject the add_state call; the expected error fragment is in
mismatched.expected.txt next to this file.
"""

from __future__ import annotations

from statewalk.context import WorkflowContext
from statewalk.interfaces import StateExecutor
from statewalk.machine import StateMachine


class OrderContext(WorkflowContext):
    total: int = 0


class InvoiceContext(WorkflowContext):
    total: int = 0


class AddOneToInvoice(StateExecutor[InvoiceContext]):
    def execute(self, ctx: InvoiceContext) -> InvoiceContext:
        return ctx.model_copy(update={"total": ctx.total + 1})


machine: StateMachine[OrderContext] = StateMachine(
    "orders", context_type=OrderContext, start="add"
)
machine.add_state("add", AddOneToInvoice())
