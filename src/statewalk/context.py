"""WorkflowContext base model and JSON dump/restore and schema-hash helpers.

Contexts are stored as JSON only. Pickle is never used.
"""

from __future__ import annotations

import hashlib
import json
from typing import ClassVar, TypeVar

from pydantic import BaseModel, ConfigDict, ValidationError

from statewalk.errors import ContextRestoreError, InvalidMachineError

__all__ = [
    "WorkflowContext",
    "context_class_name",
    "dump_context",
    "restore_context",
    "schema_hash",
]

_C = TypeVar("_C", bound="WorkflowContext")


class WorkflowContext(BaseModel):
    """Immutable, JSON-serializable data carried through a workflow.

    Subclasses declare their fields. Bump ``schema_version`` when the field layout changes
    in a way that stored data cannot be read by the new class.
    """

    model_config = ConfigDict(frozen=True)

    schema_version: ClassVar[int] = 1


def context_class_name(cls: type[BaseModel]) -> str:
    """Return the qualified name ``module.qualname`` for a context class."""
    return f"{cls.__module__}.{cls.__qualname__}"


def dump_context(ctx: WorkflowContext) -> str:
    """Serialize a context instance to a JSON string."""
    return ctx.model_dump_json()


def restore_context(cls: type[_C], json_str: str) -> _C:
    """Validate a JSON string into ``cls``.

    Raises ContextRestoreError naming the class when the input is not valid JSON
    or does not validate against the class.
    """
    try:
        return cls.model_validate_json(json_str)
    except ValidationError as exc:
        raise ContextRestoreError(
            f"could not restore {context_class_name(cls)} from JSON: {exc.error_count()} error(s)"
        ) from exc


def schema_hash(cls: type[BaseModel]) -> str:
    """Return the SHA-256 hex digest of the canonical JSON schema of ``cls``.

    The digest is stable across processes for identical field definitions.
    Raises InvalidMachineError if the schema cannot be generated.
    """
    try:
        schema = cls.model_json_schema()
    except Exception as exc:
        raise InvalidMachineError(
            f"could not generate JSON schema for {context_class_name(cls)}: {exc}"
        ) from exc
    canonical = json.dumps(schema, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()
