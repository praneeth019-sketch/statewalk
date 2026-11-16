"""CLI behaviour for ``statewalk scaffold``: exit codes, reports, and the lazy PyYAML check."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pytest

from statewalk import cli

pytestmark = pytest.mark.ac("AC-010")

REPO_ROOT = Path(__file__).resolve().parents[1]

SPEC_YAML = """\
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

BAD_SPEC_YAML = SPEC_YAML.replace("start: validate", "start: nowhere")

GENERATED = (
    "orders_context.py",
    "orders_executors.py",
    "orders_machine.py",
    "orders_routers.py",
)

NO_YAML_CHILD = (
    "import sys\n"
    "sys.modules['yaml'] = None\n"
    "from statewalk.cli import main\n"
    "sys.exit(main(sys.argv[1:]))\n"
)


def make_project(root: Path) -> tuple[Path, Path]:
    """Create ``root/proj`` with a pyproject.toml and a package ``gen`` with __init__.py.

    Returns the package directory and the path of a valid spec file in ``root``.
    """
    project = root / "proj"
    project.mkdir()
    (project / "pyproject.toml").write_text(
        '[project]\nname = "proj"\nversion = "0.0.0"\n', encoding="utf-8"
    )
    package = project / "gen"
    package.mkdir()
    (package / "__init__.py").write_text("", encoding="utf-8")
    spec = root / "spec.yaml"
    spec.write_text(SPEC_YAML, encoding="utf-8")
    return package, spec


def run_cli(*args: str, cwd: Path | None = None) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, "-m", "statewalk", *args],
        capture_output=True,
        text=True,
        cwd=cwd,
        check=False,
        timeout=120,
    )


def package_names(package: Path) -> list[str]:
    return sorted(p.name for p in package.iterdir())


@pytest.mark.subprocess
def test_scaffold_writes_generated_files_and_no_project_files(tmp_path: Path) -> None:
    package, spec = make_project(tmp_path)
    pyproject = tmp_path / "proj" / "pyproject.toml"
    before = pyproject.read_bytes()

    result = run_cli("scaffold", str(spec), "--dest", str(package))

    assert result.returncode == 0, result.stderr
    assert package_names(package) == sorted([*GENERATED, "__init__.py"])
    assert (package / "__init__.py").read_text(encoding="utf-8") == ""
    assert pyproject.read_bytes() == before
    assert "summary: 4 written, 0 skipped, 0 overwritten" in result.stdout


@pytest.mark.subprocess
def test_second_run_skips_existing_files_and_reports_them(tmp_path: Path) -> None:
    package, spec = make_project(tmp_path)
    assert run_cli("scaffold", str(spec), "--dest", str(package)).returncode == 0
    (package / "orders_machine.py").write_text("# hand edited\n", encoding="utf-8")

    result = run_cli("scaffold", str(spec), "--dest", str(package))

    assert result.returncode == 0, result.stderr
    assert "skipped:     " in result.stdout
    assert "orders_machine.py (already exists)" in result.stdout
    assert "use --force to overwrite" in result.stdout
    assert "summary: 0 written, 4 skipped, 0 overwritten" in result.stdout
    assert (package / "orders_machine.py").read_text(encoding="utf-8") == "# hand edited\n"


@pytest.mark.subprocess
def test_force_overwrites_existing_files(tmp_path: Path) -> None:
    package, spec = make_project(tmp_path)
    assert run_cli("scaffold", str(spec), "--dest", str(package)).returncode == 0
    (package / "orders_machine.py").write_text("# hand edited\n", encoding="utf-8")

    result = run_cli("scaffold", str(spec), "--dest", str(package), "--force")

    assert result.returncode == 0, result.stderr
    assert "overwritten: " in result.stdout
    assert "summary: 0 written, 0 skipped, 4 overwritten" in result.stdout
    assert "def build_machine()" in (package / "orders_machine.py").read_text(encoding="utf-8")


@pytest.mark.subprocess
def test_invalid_spec_exits_2_and_writes_nothing(tmp_path: Path) -> None:
    package, _ = make_project(tmp_path)
    bad = tmp_path / "bad.yaml"
    bad.write_text(BAD_SPEC_YAML, encoding="utf-8")

    result = run_cli("scaffold", str(bad), "--dest", str(package))

    assert result.returncode == 2
    assert result.stderr.startswith("statewalk: error:")
    assert "Traceback" not in result.stderr
    assert package_names(package) == ["__init__.py"]


@pytest.mark.subprocess
def test_missing_destination_exits_3(tmp_path: Path) -> None:
    _, spec = make_project(tmp_path)
    absent = tmp_path / "absent"

    result = run_cli("scaffold", str(spec), "--dest", str(absent))

    assert result.returncode == 3
    assert "does not exist" in result.stderr
    assert not absent.exists()


@pytest.mark.subprocess
def test_destination_outside_python_project_exits_3(tmp_path: Path) -> None:
    _, spec = make_project(tmp_path)
    plain = tmp_path / "plain"
    plain.mkdir()

    result = run_cli("scaffold", str(spec), "--dest", str(plain))

    assert result.returncode == 3
    assert "not inside a Python project" in result.stderr
    assert list(plain.iterdir()) == []


@pytest.mark.subprocess
def test_missing_pyyaml_exits_4_with_install_hint(tmp_path: Path) -> None:
    package, spec = make_project(tmp_path)

    result = subprocess.run(
        [
            sys.executable,
            "-c",
            NO_YAML_CHILD,
            "scaffold",
            str(spec),
            "--dest",
            str(package),
        ],
        capture_output=True,
        text=True,
        cwd=tmp_path,
        check=False,
        timeout=120,
    )

    assert result.returncode == 4
    assert 'uv add "statewalk[scaffold]"' in result.stderr
    assert package_names(package) == ["__init__.py"]


@pytest.mark.subprocess
def test_help_lists_scaffold_subcommand(tmp_path: Path) -> None:
    result = run_cli("--help", cwd=tmp_path)

    assert result.returncode == 0, result.stderr
    assert "scaffold" in result.stdout


@pytest.mark.subprocess
def test_scaffold_help_mentions_dest_and_force(tmp_path: Path) -> None:
    result = run_cli("scaffold", "--help", cwd=tmp_path)

    assert result.returncode == 0, result.stderr
    assert "--dest" in result.stdout
    assert "--force" in result.stdout


@pytest.mark.subprocess
def test_console_script_runs_scaffold_help() -> None:
    result = subprocess.run(
        ["uv", "run", "--frozen", "statewalk", "scaffold", "--help"],
        capture_output=True,
        text=True,
        cwd=REPO_ROOT,
        check=False,
        timeout=300,
    )

    assert result.returncode == 0, result.stderr
    assert "--dest" in result.stdout
    assert "--force" in result.stdout


def test_main_returns_2_for_missing_dest_argument(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    _, spec = make_project(tmp_path)

    assert cli.main(["scaffold", str(spec)]) == 2
    assert "--dest" in capsys.readouterr().err


def test_unexpected_error_exits_1_without_traceback(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    package, spec = make_project(tmp_path)

    def broken_write(*_args: object, **_kwargs: object) -> None:
        raise OSError("disk full")

    monkeypatch.setattr(cli, "write_files", broken_write)

    assert cli.main(["scaffold", str(spec), "--dest", str(package)]) == 1
    err = capsys.readouterr().err
    assert "disk full" in err
    assert "Traceback" not in err
