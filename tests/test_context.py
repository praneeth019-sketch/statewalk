"""Tests for WorkflowContext, JSON dump/restore, and schema hashing."""

from __future__ import annotations

import subprocess
import sys
from typing import Any

import pytest
from pydantic import ValidationError

from statewalk.context import (
    WorkflowContext,
    context_class_name,
    dump_context,
    restore_context,
    schema_hash,
)
from statewalk.errors import ContextRestoreError, InvalidMachineError


class OrderContext(WorkflowContext):
    order_id: str
    amount: int


class OrderContextV2(WorkflowContext):
    schema_version = 2  # type: ignore[misc]

    order_id: str


class AmountChanged(WorkflowContext):
    order_id: str
    amount: float


class Unschemable(WorkflowContext):
    pass


@pytest.mark.ac("AC-001")
def test_valid_subclass_construction() -> None:
    ctx = OrderContext(order_id="o-1", amount=5)
    assert ctx.order_id == "o-1"
    assert ctx.amount == 5


@pytest.mark.ac("AC-001")
def test_invalid_subclass_construction_raises_validation_error() -> None:
    with pytest.raises(ValidationError):
        OrderContext(order_id="o-1", amount="not-a-number")  # type: ignore[arg-type]
    with pytest.raises(ValidationError):
        OrderContext(order_id="o-1")  # type: ignore[call-arg]


@pytest.mark.ac("AC-001")
def test_frozen_assignment_raises() -> None:
    ctx = OrderContext(order_id="o-1", amount=5)
    with pytest.raises(ValidationError):
        ctx.amount = 6  # type: ignore[misc]


def test_schema_version_default_is_one() -> None:
    assert WorkflowContext.schema_version == 1
    assert OrderContext.schema_version == 1


def test_schema_version_can_be_overridden() -> None:
    assert OrderContextV2.schema_version == 2
    assert OrderContext.schema_version == 1


def test_round_trip_dump_and_restore() -> None:
    ctx = OrderContext(order_id="o-9", amount=42)
    text = dump_context(ctx)
    restored = restore_context(OrderContext, text)
    assert restored == ctx
    assert isinstance(restored, OrderContext)


def test_dump_produces_json_object() -> None:
    text = dump_context(OrderContext(order_id="o-9", amount=42))
    assert text == '{"order_id":"o-9","amount":42}'


@pytest.mark.parametrize(
    "bad",
    [
        "",
        "{not json",
        '{"order_id": "o-1"}',
        '{"order_id": "o-1", "amount": "x"}',
        "[1, 2, 3]",
    ],
)
def test_corrupt_json_raises_context_restore_error(bad: str) -> None:
    with pytest.raises(ContextRestoreError) as info:
        restore_context(OrderContext, bad)
    assert "OrderContext" in str(info.value)


def test_restore_error_chains_validation_error() -> None:
    with pytest.raises(ContextRestoreError) as info:
        restore_context(OrderContext, "{")
    assert isinstance(info.value.__cause__, ValidationError)


def _make_model() -> type[WorkflowContext]:
    # Same class name and fields built in separate scopes; schema titles include the name.
    class Thing(WorkflowContext):
        name: str
        count: int

    return Thing


def test_schema_hash_equal_for_identical_models() -> None:
    first = _make_model()
    second = _make_model()
    assert first is not second
    assert schema_hash(first) == schema_hash(first)
    assert schema_hash(first) == schema_hash(second)


def test_schema_hash_differs_when_field_type_changes() -> None:
    assert schema_hash(OrderContext) != schema_hash(AmountChanged)


def test_schema_hash_is_sha256_hex() -> None:
    digest = schema_hash(OrderContext)
    assert len(digest) == 64
    int(digest, 16)


def test_schema_hash_failure_raises_invalid_machine_error(monkeypatch: pytest.MonkeyPatch) -> None:
    def boom(cls: Any, *args: Any, **kwargs: Any) -> dict[str, Any]:
        raise RuntimeError("no schema")

    monkeypatch.setattr(Unschemable, "model_json_schema", classmethod(boom))
    with pytest.raises(InvalidMachineError) as info:
        schema_hash(Unschemable)
    assert "Unschemable" in str(info.value)


def test_context_class_name_is_qualified() -> None:
    assert context_class_name(OrderContext) == f"{__name__}.OrderContext"


_HASH_SCRIPT = """
from statewalk.context import WorkflowContext, schema_hash

class Payment(WorkflowContext):
    payer: str
    amount_cents: int
    tags: list[str] = []

print(schema_hash(Payment))
"""


@pytest.mark.subprocess
def test_schema_hash_stable_across_fresh_processes() -> None:
    digests = []
    for _ in range(2):
        proc = subprocess.run(
            [sys.executable, "-c", _HASH_SCRIPT],
            capture_output=True,
            text=True,
            check=True,
        )
        digests.append(proc.stdout.strip())
    assert len(digests[0]) == 64
    assert digests[0] == digests[1]
