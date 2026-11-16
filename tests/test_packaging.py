"""Packaging checks (AC-011): base wheel install in a fresh venv, metadata, and a static import scan.

The subprocess tests build the wheel and a Python 3.10 venv under pytest's tmp_path_factory, so
nothing is written into the repository tree. A build or install failure fails the test; it is
never skipped.
"""

from __future__ import annotations

import ast
import subprocess
import zipfile
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
PKG_ROOT = REPO_ROOT / "src" / "statewalk"

# Modules that may import optional or forbidden dependencies (scaffold CLI and its entry points).
SCAFFOLD_ONLY_MODULES = {"scaffold.py", "cli.py", "__main__.py"}
FORBIDDEN_RUNTIME_IMPORTS = {"yaml", "llmsession", "litellm"}
FORBIDDEN_SERIALISATION_IMPORTS = {"pickle", "_pickle", "marshal", "shelve"}


def _run(args: list[str], cwd: Path) -> subprocess.CompletedProcess[str]:
    result = subprocess.run(args, cwd=cwd, capture_output=True, text=True, check=False)
    if result.returncode != 0:
        pytest.fail(
            f"command failed ({result.returncode}): {' '.join(args)}\n"
            f"stdout:\n{result.stdout}\nstderr:\n{result.stderr}"
        )
    return result


# Runs in the installed venv: import the package, build a Runner, then report what was loaded.
PROBE_SCRIPT = """\
import sys
import statewalk
from statewalk import InMemoryStore, Runner, StateExecutor, StateMachine, WorkflowContext


class Ctx(WorkflowContext):
    n: int = 0


class Noop(StateExecutor[Ctx]):
    def execute(self, ctx: Ctx) -> Ctx:
        return ctx


machine = StateMachine("probe", context_type=Ctx, start="only")
machine.add_state("only", Noop())
Runner(machine, InMemoryStore())
print("LOADED", statewalk.__file__)
OPTIONAL = [m for m in ("llmsession", "litellm", "yaml") if m in sys.modules]
print("OPTIONAL", sorted(OPTIONAL))
"""


@pytest.fixture(scope="module")
def installed(tmp_path_factory: pytest.TempPathFactory) -> tuple[Path, Path]:
    """Build the wheel, create a Python 3.10 venv and install only that wheel into it.

    Returns (wheel_path, venv_python).
    """
    base = tmp_path_factory.mktemp("packaging")
    wheel_dir = base / "wheels"
    venv_dir = base / "venv"
    _run(["uv", "build", "--wheel", "--out-dir", str(wheel_dir)], cwd=REPO_ROOT)
    wheels = sorted(wheel_dir.glob("statewalk-*.whl"))
    if len(wheels) != 1:
        pytest.fail(f"expected exactly one statewalk wheel in {wheel_dir}, found {wheels}")
    wheel = wheels[0]
    _run(["uv", "venv", str(venv_dir), "--python", "3.10"], cwd=base)
    venv_python = venv_dir / "bin" / "python"
    _run(["uv", "pip", "install", "--python", str(venv_python), str(wheel)], cwd=base)
    return wheel, venv_python


def _metadata_lines(wheel: Path) -> list[str]:
    with zipfile.ZipFile(wheel) as archive:
        names = [n for n in archive.namelist() if n.endswith(".dist-info/METADATA")]
        if len(names) != 1:
            pytest.fail(f"expected one METADATA file in {wheel.name}, found {names}")
        text = archive.read(names[0]).decode("utf-8")
    return text.splitlines()


@pytest.mark.subprocess
@pytest.mark.ac("AC-011")
def test_base_wheel_requires_only_pydantic_and_scaffold_extra_gates_pyyaml(
    installed: tuple[Path, Path],
) -> None:
    wheel, _ = installed
    lines = _metadata_lines(wheel)
    requires = [line.split(":", 1)[1].strip() for line in lines if line.startswith("Requires-Dist:")]
    # Build tools may write marker quotes either way; normalise before comparing.
    normalised = [r.replace("'", '"') for r in requires]
    base = [r for r in normalised if "extra ==" not in r]
    extra = [r for r in normalised if "extra ==" in r]

    assert len(base) == 1, f"base install must require exactly one package, got {base}"
    assert base[0].startswith("pydantic"), f"base requirement must be pydantic, got {base[0]}"
    assert len(extra) == 1, f"expected one extra-gated requirement, got {extra}"
    assert extra[0].startswith("pyyaml"), f"extra-gated requirement must be pyyaml, got {extra[0]}"
    assert 'extra == "scaffold"' in extra[0], f"pyyaml must be gated by scaffold: {extra[0]}"
    assert "Provides-Extra: scaffold" in lines


@pytest.mark.subprocess
@pytest.mark.ac("AC-011")
def test_base_install_imports_and_keeps_optional_modules_out_of_sys_modules(
    installed: tuple[Path, Path],
) -> None:
    _, venv_python = installed
    script = PROBE_SCRIPT
    # -I: no current-directory or environment imports, so only the installed wheel is used.
    result = _run([str(venv_python), "-I", "-c", script], cwd=venv_python.parent)
    lines = dict(
        line.split(" ", 1) for line in result.stdout.splitlines() if line.startswith(("LOADED", "OPTIONAL"))
    )
    assert "site-packages" in lines["LOADED"], f"statewalk not loaded from venv: {lines['LOADED']}"
    assert lines["OPTIONAL"] == "[]", f"optional modules imported at runtime: {lines['OPTIONAL']}"


@pytest.mark.subprocess
@pytest.mark.ac("AC-011")
def test_wheel_contains_py_typed_marker(installed: tuple[Path, Path]) -> None:
    wheel, _ = installed
    with zipfile.ZipFile(wheel) as archive:
        names = set(archive.namelist())
    assert "statewalk/py.typed" in names, "statewalk/py.typed missing from the wheel"


def _package_files() -> list[Path]:
    files = sorted(PKG_ROOT.rglob("*.py"))
    assert files, f"no Python files found under {PKG_ROOT}"
    return files


def _imported_modules(path: Path) -> list[tuple[str, int]]:
    """Return (dotted module name, relative level) for every import in the file, at any depth."""
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    found: list[tuple[str, int]] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            found.extend((alias.name, 0) for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            found.append((node.module or "", node.level))
    return found


@pytest.mark.ac("AC-011")
def test_runtime_modules_do_not_import_yaml_llmsession_or_litellm() -> None:
    offenders: list[str] = []
    for path in _package_files():
        if path.name in SCAFFOLD_ONLY_MODULES:
            continue
        for module, level in _imported_modules(path):
            if level:
                continue
            top = module.split(".")[0]
            if top in FORBIDDEN_RUNTIME_IMPORTS:
                offenders.append(f"{path.relative_to(REPO_ROOT)} imports {module}")
            if module.startswith(("statewalk.scaffold", "statewalk.cli")):
                offenders.append(f"{path.relative_to(REPO_ROOT)} imports {module}")
    assert not offenders, "runtime modules import forbidden dependencies:\n" + "\n".join(offenders)


def test_no_module_imports_pickle_marshal_or_shelve() -> None:
    offenders: list[str] = []
    for path in _package_files():
        for module, _level in _imported_modules(path):
            if module.split(".")[0] in FORBIDDEN_SERIALISATION_IMPORTS:
                offenders.append(f"{path.relative_to(REPO_ROOT)} imports {module}")
    assert not offenders, "REQ-014 no-pickle rule violated:\n" + "\n".join(offenders)
