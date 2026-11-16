"""Tests for statewalk.records: enums, JSON round trips, error info and store rows."""

from __future__ import annotations

import enum
from datetime import datetime, timezone

import pytest

from statewalk.records import (
    MAX_TRACEBACK_CHARS,
    ChosenBy,
    ErrorInfo,
    NewStep,
    NewTransition,
    RunHistory,
    RunInfo,
    RunRow,
    RunStatus,
    RunUpdate,
    StepKind,
    StepRecord,
    StepRow,
    Transition,
    TransitionRow,
    truncate_traceback,
)

NOW = datetime(2026, 1, 2, 3, 4, 5, tzinfo=timezone.utc)


def test_run_status_values_are_exact() -> None:
    assert {member.value for member in RunStatus} == {"running", "waiting", "failed", "completed"}


def test_step_kind_values_are_exact() -> None:
    assert {member.value for member in StepKind} == {"executor", "wait", "resume"}


def test_chosen_by_values_are_exact() -> None:
    assert {member.value for member in ChosenBy} == {"static", "router"}


def test_enums_are_str_based_plain_enums() -> None:
    for enum_cls in (RunStatus, StepKind, ChosenBy):
        assert issubclass(enum_cls, enum.Enum)
        assert issubclass(enum_cls, str)
    assert RunStatus("waiting") is RunStatus.WAITING
    assert RunStatus.COMPLETED == "completed"


def test_step_record_has_no_status_field() -> None:
    assert "status" not in StepRecord.model_fields


def test_transition_json_round_trip() -> None:
    original = Transition(
        seq=1,
        step_seq=2,
        from_state="a",
        to_state="b",
        chosen_by=ChosenBy.ROUTER,
        router="pick_b",
        at=NOW,
    )
    restored = Transition.model_validate_json(original.model_dump_json())
    assert restored == original


def test_error_info_json_round_trip() -> None:
    original = ErrorInfo(type="ValueError", message="bad", traceback="Traceback ...")
    restored = ErrorInfo.model_validate_json(original.model_dump_json())
    assert restored == original


def test_step_record_json_round_trip_with_plain_values() -> None:
    original = StepRecord(
        seq=1,
        kind=StepKind.EXECUTOR,
        state="fetch",
        started_at=NOW,
        ended_at=NOW,
        duration_s=0.5,
        error=ErrorInfo(type="RuntimeError", message="boom"),
        input={"x": 1},
        context={"y": [1, 2]},
    )
    restored = StepRecord.model_validate_json(original.model_dump_json())
    assert restored == original


def test_run_info_and_history_construct() -> None:
    step = StepRecord(seq=1, kind=StepKind.WAIT, state="review", started_at=NOW)
    transition = Transition(
        seq=1, step_seq=1, from_state="review", to_state="done", chosen_by=ChosenBy.STATIC, at=NOW
    )
    history = RunHistory(steps=[step], transitions=[transition])
    assert RunHistory.model_validate_json(history.model_dump_json()) == history
    info = RunInfo(
        run_id="r1",
        status=RunStatus.WAITING,
        position="review",
        step_count=1,
        fingerprint_matches=True,
        revision=3,
    )
    assert info.error is None and info.lease_owner is None


def test_truncate_traceback_respects_constant() -> None:
    long_text = "x" * (MAX_TRACEBACK_CHARS * 3)
    truncated = truncate_traceback(long_text)
    assert len(truncated) == MAX_TRACEBACK_CHARS
    assert truncated.startswith("x")
    short_text = "short"
    assert truncate_traceback(short_text) == short_text


def test_error_info_from_exception_truncates_long_traceback(monkeypatch: pytest.MonkeyPatch) -> None:
    def fake_format(*_args: object, **_kwargs: object) -> list[str]:
        return ["y" * (MAX_TRACEBACK_CHARS * 2)]

    monkeypatch.setattr("statewalk.records._traceback.format_exception", fake_format)
    info = ErrorInfo.from_exception(KeyError("missing"))
    assert info.traceback is not None
    assert len(info.traceback) <= MAX_TRACEBACK_CHARS


def test_error_info_from_exception_records_type_message_and_traceback() -> None:
    try:
        raise ValueError("bad input")
    except ValueError as exc:
        info = ErrorInfo.from_exception(exc)
    assert info.type == "ValueError"
    assert info.message == "bad input"
    assert info.traceback is not None
    assert "bad input" in info.traceback


def test_store_rows_construct_and_round_trip() -> None:
    run_row = RunRow(
        run_id="r1",
        machine_name="m",
        machine_fingerprint="fp",
        context_class="pkg.Ctx",
        context_version=1,
        context_schema_hash="h",
        pydantic_version="2.14.3",
        status=RunStatus.RUNNING,
        position="start",
        context_json="{}",
        step_count=0,
        revision=0,
        created_at=NOW,
        updated_at=NOW,
    )
    assert RunRow.model_validate_json(run_row.model_dump_json()) == run_row
    assert "expects" not in RunRow.model_fields
    assert "expected_revision" not in RunUpdate.model_fields
    assert "expects" not in RunUpdate.model_fields

    update = RunUpdate(
        status=RunStatus.COMPLETED,
        position=None,
        context_json="{}",
        context_class="pkg.Ctx",
        context_version=1,
        context_schema_hash="h",
        pydantic_version="2.14.3",
        step_count=1,
        updated_at=NOW,
    )
    assert RunUpdate.model_validate_json(update.model_dump_json()) == update

    new_step = NewStep(step_index=0, kind=StepKind.EXECUTOR, state="start", started_at=NOW)
    new_transition = NewTransition(
        step_index=0, from_state="start", to_state="end", chosen_by=ChosenBy.STATIC, at=NOW
    )
    step_row = StepRow(
        run_id="r1", seq=1, kind=StepKind.EXECUTOR, state="start", started_at=NOW
    )
    transition_row = TransitionRow(
        run_id="r1",
        seq=1,
        step_seq=1,
        from_state="start",
        to_state="end",
        chosen_by=ChosenBy.STATIC,
        at=NOW,
    )
    assert NewStep.model_validate_json(new_step.model_dump_json()) == new_step
    assert NewTransition.model_validate_json(new_transition.model_dump_json()) == new_transition
    assert StepRow.model_validate_json(step_row.model_dump_json()) == step_row
    assert TransitionRow.model_validate_json(transition_row.model_dump_json()) == transition_row
