"""Scaffold spec validation: accepted shapes, hostile specs, YAML reading and error contracts."""

from __future__ import annotations

import copy
import sys
from pathlib import Path
from typing import Any

import pytest

from statewalk.scaffold import (
    SpecError,
    YamlUnavailableError,
    load_spec_file,
    parse_spec,
    parse_yaml,
)

SAMPLE_YAML = """\
machine: orders
context:
  name: OrderContext
  fields: {order_id: str, amount: float, approved: bool}
start: validate
states:
  validate: {next: [review, reject], router: ValidateRouter}
  review:   {wait: {input: ApprovalInput, fields: {approved: bool}}, next: [publish]}
  publish:  {}
  reject:   {}
"""


def sample_data() -> dict[str, Any]:
    data: dict[str, Any] = parse_yaml(SAMPLE_YAML)
    return data


def test_corrected_sample_spec_is_accepted() -> None:
    spec = parse_spec(sample_data())
    assert spec.machine == "orders"
    assert list(spec.states) == ["validate", "review", "publish", "reject"]
    assert spec.context.fields["approved"] == "bool"


def test_optional_and_list_types_are_normalised() -> None:
    data = sample_data()
    data["context"]["fields"] = {
        "order_id": "str",
        "amount": "float",
        "approved": "bool",
        "tags": "list[str]",
        "meta": "dict[str, str]",
        "note": "Optional[str]",
        "count": "int|None",
    }
    spec = parse_spec(data)
    assert spec.context.fields["note"] == "str | None"
    assert spec.context.fields["count"] == "int | None"
    assert spec.context.fields["tags"] == "list[str]"
    assert spec.context.fields["meta"] == "dict[str, str]"


def test_state_entry_may_be_null_for_terminal_state() -> None:
    data = sample_data()
    data["states"]["publish"] = None
    spec = parse_spec(data)
    assert spec.states["publish"].next == []


def test_wait_field_missing_from_context_is_rejected() -> None:
    data = sample_data()
    data["context"]["fields"].pop("approved")
    with pytest.raises(SpecError, match="approved") as info:
        parse_spec(data)
    assert "context.fields must contain the union of all fields" in str(info.value)


def test_wait_field_with_different_type_is_rejected() -> None:
    data = sample_data()
    data["context"]["fields"]["approved"] = "str"
    with pytest.raises(SpecError, match="approved") as info:
        parse_spec(data)
    assert "identical types" in str(info.value)


@pytest.mark.parametrize(
    ("label", "mutate"),
    [
        ("keyword machine", lambda d: d.update(machine="class")),
        ("keyword state", lambda d: _rename_state(d, "review", "import")),
        ("keyword context field", lambda d: d["context"]["fields"].update({"lambda": "str"})),
        ("dotted machine", lambda d: d.update(machine="a.b")),
        ("path-like machine", lambda d: d.update(machine="../x")),
        ("leading underscore", lambda d: d.update(machine="_hidden")),
        (
            "call expression type",
            lambda d: d["context"]["fields"].update({"order_id": "__import__('os')"}),
        ),
        ("unlisted generic type", lambda d: d["context"]["fields"].update({"amount": "list[int]"})),
        ("reserved context name", lambda d: d["context"].update(name="BaseModel")),
        ("reserved field name", lambda d: d["context"]["fields"].update({"schema_version": "int"})),
        ("model_ field name", lambda d: d["context"]["fields"].update({"model_config": "int"})),
        ("unknown next", lambda d: d["states"]["publish"].update(next=["nowhere"])),
        ("two next without router", lambda d: d["states"]["validate"].pop("router")),
        ("router with one next", lambda d: d["states"]["validate"].update(next=["review"])),
        ("wait start state", lambda d: d.update(start="review")),
        ("missing start", lambda d: d.update(start="nowhere")),
        ("unreachable state", lambda d: d["states"].update(orphan={})),
        ("shared router class", lambda d: _share_router(d)),
        ("generated class clash", lambda d: _clash_classes(d)),
        ("unknown top-level key", lambda d: d.update(extra=1)),
        ("unknown state key", lambda d: d["states"]["publish"].update(run="x")),
        (
            "duplicate next target",
            lambda d: d["states"]["validate"].update(
                next=["review", "review"], router="ValidateRouter"
            ),
        ),
        ("no states", lambda d: d.update(states={})),
    ],
)
def test_hostile_or_invalid_specs_are_rejected(label: str, mutate: Any) -> None:
    data = copy.deepcopy(sample_data())
    mutate(data)
    with pytest.raises(SpecError):
        parse_spec(data)


def _rename_state(data: dict[str, Any], old: str, new: str) -> None:
    data["states"][new] = data["states"].pop(old)
    for entry in data["states"].values():
        entry["next"] = [new if t == old else t for t in entry.get("next", [])]


def _share_router(data: dict[str, Any]) -> None:
    data["states"]["review"]["router"] = "ValidateRouter"
    data["states"]["review"]["next"] = ["publish", "reject"]


def _clash_classes(data: dict[str, Any]) -> None:
    # A state named "validate" generates ValidateExecutor; a router with that name clashes.
    data["states"]["publish"]["router"] = "PublishExecutor"
    data["states"]["publish"]["next"] = ["reject", "review"]


def test_duplicate_state_name_in_yaml_text_is_rejected() -> None:
    text = SAMPLE_YAML + "  publish: {}\n"
    with pytest.raises(SpecError, match="duplicate key 'publish'"):
        parse_yaml(text)


def test_yaml_syntax_error_is_spec_error() -> None:
    with pytest.raises(SpecError, match="invalid YAML"):
        parse_yaml("machine: [unclosed\n")


def test_non_mapping_spec_is_spec_error() -> None:
    with pytest.raises(SpecError):
        parse_spec(["not", "a", "mapping"])


def test_missing_pyyaml_is_reported_as_yaml_unavailable(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(sys.modules, "yaml", None)
    with pytest.raises(YamlUnavailableError, match="statewalk\\[scaffold\\]"):
        parse_yaml(SAMPLE_YAML)


def test_missing_pyyaml_is_detected_before_the_spec_file_is_read(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setitem(sys.modules, "yaml", None)
    with pytest.raises(YamlUnavailableError):
        load_spec_file(tmp_path / "missing.yaml")


def test_missing_spec_file_is_spec_error(tmp_path: Path) -> None:
    with pytest.raises(SpecError, match="does not exist"):
        load_spec_file(tmp_path / "missing.yaml")


def test_load_spec_file_reads_valid_spec(tmp_path: Path) -> None:
    path = tmp_path / "spec.yaml"
    path.write_text(SAMPLE_YAML, encoding="utf-8")
    assert load_spec_file(path).machine == "orders"
