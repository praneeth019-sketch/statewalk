"""Scaffold rendering and write policy: file names, skip/force, destination checks, imports."""

from __future__ import annotations

import ast
import importlib
import sys
import uuid
from pathlib import Path

import pytest

import statewalk
from statewalk.scaffold import (
    DestinationError,
    ScaffoldError,
    SpecError,
    WriteReport,
    parse_spec,
    parse_yaml,
    render,
    write_files,
)
from tests.test_scaffold_spec import SAMPLE_YAML, sample_data


def make_project(root: Path, package: str = "gen") -> Path:
    """Create ``root/proj`` with a pyproject.toml and return ``root/proj/<package>``."""
    project = root / "proj"
    project.mkdir()
    (project / "pyproject.toml").write_text('[project]\nname = "proj"\n', encoding="utf-8")
    dest = project / package
    dest.mkdir()
    return dest


def generate(dest: Path, force: bool = False) -> WriteReport:
    return write_files(render(parse_spec(sample_data())), dest, force=force)


def test_sample_spec_renders_expected_file_names() -> None:
    files = render(parse_spec(sample_data()))
    assert set(files) == {
        "orders_context.py",
        "orders_executors.py",
        "orders_routers.py",
        "orders_machine.py",
    }


def test_routers_file_is_omitted_without_routers() -> None:
    data = sample_data()
    data["states"]["validate"] = {"next": ["review"]}
    data["states"].pop("reject")
    files = render(parse_spec(data))
    assert "orders_routers.py" not in files


def test_rendered_context_has_defaults_schema_version_and_input_model() -> None:
    context = render(parse_spec(sample_data()))["orders_context.py"]
    assert "schema_version: ClassVar[int] = 1" in context
    assert 'order_id: str = ""' in context
    assert "amount: float = 0.0" in context
    assert "approved: bool = False" in context
    assert "class ApprovalInput(BaseModel):" in context


def test_optional_field_defaults_to_none() -> None:
    data = sample_data()
    data["context"]["fields"]["note"] = "str | None"
    context = render(parse_spec(data))["orders_context.py"]
    assert "note: str | None = None" in context


def test_rendered_names_do_not_include_package_or_project_files() -> None:
    files = render(parse_spec(sample_data()))
    assert "__init__.py" not in files
    assert "pyproject.toml" not in files


def test_write_creates_only_generated_files(tmp_path: Path) -> None:
    dest = make_project(tmp_path)
    report = generate(dest)
    assert sorted(report.written) == [
        "orders_context.py",
        "orders_executors.py",
        "orders_machine.py",
        "orders_routers.py",
    ]
    assert report.skipped == () and report.overwritten == ()
    assert sorted(p.name for p in dest.iterdir()) == sorted(report.written)
    assert not (dest / "__init__.py").exists()
    assert (dest.parent / "pyproject.toml").read_text(encoding="utf-8").startswith("[project]")


def test_existing_files_are_skipped_and_listed(tmp_path: Path) -> None:
    dest = make_project(tmp_path)
    (dest / "orders_machine.py").write_text("# hand edited\n", encoding="utf-8")
    report = generate(dest)
    assert report.skipped == ("orders_machine.py",)
    assert "orders_context.py" in report.written
    assert (dest / "orders_machine.py").read_text(encoding="utf-8") == "# hand edited\n"


def test_force_overwrites_and_lists_overwritten(tmp_path: Path) -> None:
    dest = make_project(tmp_path)
    (dest / "orders_machine.py").write_text("# hand edited\n", encoding="utf-8")
    report = generate(dest, force=True)
    assert report.overwritten == ("orders_machine.py",)
    assert report.skipped == ()
    assert "def build_machine()" in (dest / "orders_machine.py").read_text(encoding="utf-8")


def test_missing_destination_is_destination_error(tmp_path: Path) -> None:
    project = tmp_path / "proj"
    project.mkdir()
    (project / "pyproject.toml").write_text("[project]\n", encoding="utf-8")
    with pytest.raises(DestinationError, match="does not exist"):
        generate(project / "absent")


def test_destination_without_project_file_is_destination_error(tmp_path: Path) -> None:
    dest = tmp_path / "plain"
    dest.mkdir()
    with pytest.raises(DestinationError, match="not inside a Python project"):
        generate(dest)
    assert list(dest.iterdir()) == []


def test_destination_that_is_a_file_is_destination_error(tmp_path: Path) -> None:
    target = tmp_path / "file.txt"
    target.write_text("x", encoding="utf-8")
    with pytest.raises(DestinationError, match="not a directory"):
        generate(target)


def test_name_that_escapes_destination_is_refused(tmp_path: Path) -> None:
    dest = make_project(tmp_path)
    with pytest.raises(ScaffoldError, match="plain file name"):
        write_files({"../escape.py": "x"}, dest)
    assert not (dest.parent / "escape.py").exists()
    assert list(dest.iterdir()) == []


def test_hostile_spec_writes_nothing(tmp_path: Path) -> None:
    dest = make_project(tmp_path)
    data = sample_data()
    data["context"]["fields"]["order_id"] = "__import__('os')"
    with pytest.raises(SpecError):
        render(parse_spec(data))
    assert list(dest.iterdir()) == []


def test_duplicate_state_in_yaml_text_writes_nothing(tmp_path: Path) -> None:
    dest = make_project(tmp_path)
    with pytest.raises(SpecError):
        parse_spec(parse_yaml(SAMPLE_YAML + "  publish: {}\n"))
    assert list(dest.iterdir()) == []


def test_generated_modules_compile() -> None:
    for source in render(parse_spec(sample_data())).values():
        compile(source, "<generated>", "exec")


def test_generated_modules_use_public_statewalk_api_only() -> None:
    for source in render(parse_spec(sample_data())).values():
        for node in ast.walk(ast.parse(source)):
            if isinstance(node, ast.ImportFrom) and node.module and node.level == 0:
                if node.module.startswith("statewalk"):
                    assert node.module == "statewalk"
                assert all(alias.name != "*" for alias in node.names)


def test_generated_package_imports_and_runs_end_to_end(tmp_path: Path) -> None:
    package = f"gen_{uuid.uuid4().hex[:10]}"
    dest = make_project(tmp_path, package=package)
    (dest / "__init__.py").write_text("", encoding="utf-8")
    generate(dest)

    sys.path.insert(0, str(dest.parent))
    try:
        machine_mod = importlib.import_module(f"{package}.orders_machine")
        context_mod = importlib.import_module(f"{package}.orders_context")
        routers_mod = importlib.import_module(f"{package}.orders_routers")
        machine = machine_mod.build_machine()
        machine.validate()

        ctx_cls = context_mod.OrderContext
        assert ctx_cls.schema_version == 1
        assert ctx_cls().amount == 0.0
        assert issubclass(ctx_cls, statewalk.WorkflowContext)
        assert routers_mod.ValidateRouter().route(ctx_cls(order_id="A")) == "review"

        runner = statewalk.Runner(machine, statewalk.InMemoryStore())
        first = runner.run("order-1", ctx_cls(order_id="A-1"))
        assert first.status is statewalk.RunStatus.WAITING
        assert first.position == "review"
        assert first.expects == f"{package}.orders_context.ApprovalInput"

        done = runner.resume("order-1", context_mod.ApprovalInput(approved=True))
        assert done.status is statewalk.RunStatus.COMPLETED
        assert done.context.approved is True
        assert done.context.order_id == "A-1"
    finally:
        sys.path.remove(str(dest.parent))
        for name in [m for m in sys.modules if m == package or m.startswith(package + ".")]:
            del sys.modules[name]


def test_wait_state_spec_generates_input_model_class() -> None:
    files = render(parse_spec(sample_data()))
    assert "class ApprovalInput(BaseModel):" in files["orders_context.py"]
    assert "input_type=ApprovalInput" in files["orders_machine.py"]


def test_shared_wait_input_is_generated_once() -> None:
    data = sample_data()
    data["states"]["publish"] = {"wait": {"input": "ApprovalInput", "fields": {"approved": "bool"}}}
    context = render(parse_spec(data))["orders_context.py"]
    assert context.count("class ApprovalInput(BaseModel):") == 1


def test_scaffold_module_has_no_top_level_yaml_or_engine_import() -> None:
    import statewalk.scaffold as scaffold_mod

    tree = ast.parse(Path(scaffold_mod.__file__).read_text(encoding="utf-8"))
    for node in tree.body:
        if isinstance(node, ast.Import):
            modules = [alias.name for alias in node.names]
        elif isinstance(node, ast.ImportFrom):
            modules = [node.module or ""]
        else:
            continue
        for module in modules:
            assert module.split(".")[0] != "yaml", module
            assert module != "statewalk.engine", module


def test_write_report_is_a_plain_value() -> None:
    report = WriteReport(written=("a.py",), skipped=(), overwritten=())
    assert report.written == ("a.py",)
