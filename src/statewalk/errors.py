"""Exception hierarchy for statewalk. Every public error derives from StatewalkError."""

from __future__ import annotations

__all__ = [
    "ConflictError",
    "ContextRestoreError",
    "ContextVersionError",
    "DefinitionMismatchError",
    "InvalidMachineError",
    "InvalidResumeInputError",
    "InvalidRunIdError",
    "LeaseLostError",
    "MaxStepsExceeded",
    "RunAlreadyExistsError",
    "RunBusyError",
    "RunNotFoundError",
    "RunNotResumableError",
    "StatewalkError",
    "StoreError",
]


class StatewalkError(Exception):
    """Base class for all statewalk errors."""


class InvalidMachineError(StatewalkError):
    """A state machine definition is invalid or its context schema cannot be derived."""


class InvalidRunIdError(StatewalkError):
    """A run identifier is malformed or empty."""


class RunAlreadyExistsError(StatewalkError):
    """A run with the requested identifier already exists."""


class RunNotFoundError(StatewalkError):
    """No run exists for the requested identifier."""


class RunNotResumableError(StatewalkError):
    """A run exists but is in a state that does not allow resuming."""


class RunBusyError(StatewalkError):
    """A run is currently leased by another executor."""


class LeaseLostError(StatewalkError):
    """The lease held on a run was lost or expired before the write completed."""


class DefinitionMismatchError(StatewalkError):
    """The stored run was created from a different machine definition."""


class ContextVersionError(StatewalkError):
    """The stored context schema version does not match the current class."""


class ContextRestoreError(StatewalkError):
    """A stored context could not be decoded or validated into its class."""


class InvalidResumeInputError(StatewalkError):
    """Input supplied when resuming a paused run is invalid."""


class StoreError(StatewalkError):
    """A persistence backend failed."""


class ConflictError(StatewalkError):
    """A store write was rejected because of a concurrent modification."""


class MaxStepsExceeded(StatewalkError):
    """The step cap was reached. Recorded as an error type; not raised as a public run-time error."""
