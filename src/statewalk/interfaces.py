"""Abstract interfaces that user code implements: state executors and routers."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Generic, TypeVar

from statewalk.context import WorkflowContext

__all__ = ["Router", "StateExecutor", "T"]

T = TypeVar("T", bound=WorkflowContext)


class StateExecutor(ABC, Generic[T]):
    """Performs the work of one state and returns the updated context."""

    @abstractmethod
    def execute(self, ctx: T) -> T:
        """Run the state's work against ``ctx`` and return the resulting context."""


class Router(ABC, Generic[T]):
    """Chooses the next state name from the current context."""

    @abstractmethod
    def route(self, ctx: T) -> str:
        """Return the name of the state to transition to."""
