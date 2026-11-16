"""Scaffold spec model, code rendering and write policy for ``statewalk scaffold``.

This module receives parsed YAML data. It never imports PyYAML at module level and never
imports the runtime engine. ``parse_yaml`` imports PyYAML lazily and uses ``safe_load`` only.
"""

from __future__ import annotations

import keyword
import re
from collections import deque
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Annotated, Any

from pydantic import (
    AfterValidator,
    BaseModel,
    BeforeValidator,
    ConfigDict,
    ValidationError,
    model_validator,
)

__all__ = [
    "ContextSpec",
    "DestinationError",
    "ScaffoldError",
    "ScaffoldSpec",
    "SpecError",
    "StateEntry",
    "WaitSpec",
    "WriteReport",
    "YamlUnavailableError",
    "load_spec_file",
    "parse_spec",
    "parse_yaml",
    "render",
    "write_files",
]


class ScaffoldError(Exception):
    """Base class for scaffold errors."""


class SpecError(ScaffoldError):
    """The spec is invalid or unreadable (CLI exit 2)."""


class DestinationError(ScaffoldError):
    """The destination is missing or not inside a Python project (CLI exit 3)."""


class YamlUnavailableError(ScaffoldError):
    """PyYAML is not importable (CLI exit 4)."""


# ----- identifiers and types ---------------------------------------------------------------

_IDENT_PATTERN = re.compile(r"[A-Za-z][A-Za-z0-9_]*")

# Names that generated code imports or uses, plus the context base's ClassVar.
_RESERVED_NAMES = frozenset(
    {
        "WorkflowContext",
        "StateExecutor",
        "Router",
        "StateMachine",
        "BaseModel",
        "ClassVar",
        "str",
        "int",
        "float",
        "bool",
        "list",
        "dict",
        "schema_version",
    }
)


def _check_identifier(value: str) -> str:
    if not _IDENT_PATTERN.fullmatch(value):
        raise ValueError(
            f"{value!r} is not a valid identifier (letters, digits and underscores, "
            "starting with a letter)"
        )
    if keyword.iskeyword(value):
        raise ValueError(f"{value!r} is a Python keyword")
    return value


def _check_python_name(value: str) -> str:
    """Check a name that becomes a Python class or attribute in generated code."""
    _check_identifier(value)
    if value in _RESERVED_NAMES or value.startswith("model_"):
        raise ValueError(f"{value!r} is reserved in generated code")
    return value


_TYPE_BASES = ("str", "int", "float", "bool", "list[str]", "dict[str, str]")


def _normalize_type(value: str) -> str:
    compact = "".join(value.split())
    for base in _TYPE_BASES:
        squeezed = "".join(base.split())
        if compact == squeezed:
            return base
        if compact in (f"{squeezed}|None", f"Optional[{squeezed}]"):
            return f"{base} | None"
    raise ValueError(
        f"unsupported field type {value!r}; allowed types are str, int, float, bool, "
        "list[str], dict[str, str] and their optional forms (T | None or Optional[T])"
    )


Ident = Annotated[str, AfterValidator(_check_identifier)]
PyName = Annotated[str, AfterValidator(_check_python_name)]
TypeName = Annotated[str, AfterValidator(_normalize_type)]

_DEFAULTS = {
    "str": '""',
    "int": "0",
    "float": "0.0",
    "bool": "False",
    "list[str]": "[]",
    "dict[str, str]": "{}",
}


# ----- spec models -------------------------------------------------------------------------


class _SpecModel(BaseModel):
    model_config = ConfigDict(extra="forbid")


class ContextSpec(_SpecModel):
    """Context class name and fields. Fields are the union of every field any state uses."""

    name: PyName
    fields: dict[PyName, TypeName] = {}


class WaitSpec(_SpecModel):
    """Wait-state input model name and its fields."""

    input: PyName
    fields: dict[PyName, TypeName] = {}


class StateEntry(_SpecModel):
    """One state: a wait state when ``wait`` is set, otherwise an executor state."""

    next: list[Ident] = []
    router: PyName | None = None
    wait: WaitSpec | None = None


def _empty_if_none(value: object) -> object:
    return {} if value is None else value


class ScaffoldSpec(_SpecModel):
    """A validated scaffold spec. Cross-checks run after the field checks."""

    machine: Ident
    context: ContextSpec
    start: Ident
    states: dict[Ident, Annotated[StateEntry, BeforeValidator(_empty_if_none)]]

    @model_validator(mode="after")
    def _check_graph(self) -> ScaffoldSpec:
        _validate_graph(self)
        return self


def _reachable(start: str, states: Mapping[str, StateEntry]) -> set[str]:
    seen: set[str] = {start}
    queue: deque[str] = deque([start])
    while queue:
        for target in states[queue.popleft()].next:
            if target not in seen:
                seen.add(target)
                queue.append(target)
    return seen


def _executor_class(state_name: str) -> str:
    camel = "".join(part[:1].upper() + part[1:] for part in state_name.split("_") if part)
    return f"{camel}Executor"


def _validate_graph(spec: ScaffoldSpec) -> None:
    states = spec.states
    if spec.start not in states:
        raise ValueError(f"start state {spec.start!r} is not defined in states")
    ctx_fields = spec.context.fields
    for name, entry in states.items():
        if entry.wait is not None:
            if name == spec.start:
                raise ValueError(
                    f"start state {name!r} is a wait state; begin with an executor state"
                )
            for field_name, field_type in entry.wait.fields.items():
                declared = ctx_fields.get(field_name)
                if declared is None:
                    raise ValueError(
                        f"wait state {name!r} input field {field_name!r} is not in "
                        "context.fields; context.fields must contain the union of all fields "
                        f"used by any state, so add {field_name!r} with type {field_type!r}"
                    )
                if declared != field_type:
                    raise ValueError(
                        f"wait state {name!r} input field {field_name!r} has type "
                        f"{field_type!r} but context.fields declares {declared!r}; "
                        "context.fields must contain the union of all fields used by any "
                        "state, with identical types"
                    )
        if len(set(entry.next)) != len(entry.next):
            raise ValueError(f"state {name!r} lists a next state more than once")
        for target in entry.next:
            if target not in states:
                raise ValueError(f"state {name!r} lists unknown next state {target!r}")
        if len(entry.next) > 1 and entry.router is None:
            raise ValueError(f"state {name!r} has {len(entry.next)} next states and needs a router")
        if entry.router is not None and len(entry.next) < 2:
            raise ValueError(f"state {name!r} has a router but fewer than two next states")

    unreachable = sorted(set(states) - _reachable(spec.start, states))
    if unreachable:
        raise ValueError(f"unreachable state(s): {', '.join(unreachable)}")
    _validate_generated_names(spec)


def _validate_generated_names(spec: ScaffoldSpec) -> None:
    """Every generated class name must be unique and not reserved."""
    claimed: dict[str, str] = {}

    def claim(class_name: str, where: str) -> None:
        if class_name in _RESERVED_NAMES:
            raise ValueError(f"{where} would generate class {class_name!r}, which is reserved")
        if class_name in claimed:
            raise ValueError(f"{where} and {claimed[class_name]} both generate {class_name!r}")
        claimed[class_name] = where

    claim(spec.context.name, "context")
    wait_inputs: dict[str, dict[str, str]] = {}
    routers: dict[str, str] = {}
    for name, entry in spec.states.items():
        if entry.wait is not None:
            wait = entry.wait
            if wait.input in wait_inputs:
                if wait_inputs[wait.input] != wait.fields:
                    raise ValueError(
                        f"wait input {wait.input!r} is declared with different fields in two states"
                    )
            else:
                wait_inputs[wait.input] = wait.fields
                claim(wait.input, f"wait input of state {name!r}")
        else:
            claim(_executor_class(name), f"executor of state {name!r}")
        if entry.router is not None:
            if entry.router in routers:
                raise ValueError(
                    f"router {entry.router!r} is used by states {routers[entry.router]!r} "
                    f"and {name!r}; give each state its own router class"
                )
            routers[entry.router] = name
            claim(entry.router, f"router of state {name!r}")


# ----- YAML reading ------------------------------------------------------------------------


def _import_yaml() -> Any:
    try:
        import yaml
    except ImportError as exc:
        raise YamlUnavailableError(
            'PyYAML is not installed; add it with: uv add "statewalk[scaffold]"'
        ) from exc
    return yaml


def _reject_duplicate_keys(yaml: Any, root: Any) -> None:
    """Reject repeated mapping keys, which safe_load would otherwise keep silently."""
    stack = [root]
    seen_nodes: set[int] = set()
    while stack:
        node = stack.pop()
        if node is None or id(node) in seen_nodes:
            continue
        seen_nodes.add(id(node))
        if isinstance(node, yaml.MappingNode):
            keys: set[str] = set()
            for key_node, value_node in node.value:
                if isinstance(key_node, yaml.ScalarNode):
                    if key_node.value in keys:
                        raise SpecError(
                            f"duplicate key {key_node.value!r} at line "
                            f"{key_node.start_mark.line + 1}"
                        )
                    keys.add(key_node.value)
                stack.append(key_node)
                stack.append(value_node)
        elif isinstance(node, yaml.SequenceNode):
            stack.extend(node.value)


def parse_yaml(text: str) -> Any:
    """Parse YAML text with ``safe_load``. Raises YamlUnavailableError or SpecError."""
    yaml = _import_yaml()
    try:
        _reject_duplicate_keys(yaml, yaml.compose(text, Loader=yaml.SafeLoader))
        return yaml.safe_load(text)
    except yaml.YAMLError as exc:
        raise SpecError(f"invalid YAML: {exc}") from exc


def _format_errors(exc: ValidationError) -> str:
    parts: list[str] = []
    for err in exc.errors():
        msg = str(err["msg"]).removeprefix("Value error, ")
        loc = ".".join(str(part) for part in err["loc"])
        parts.append(f"{loc}: {msg}" if loc else msg)
    return "; ".join(parts)


def parse_spec(data: object) -> ScaffoldSpec:
    """Validate parsed YAML data into a ScaffoldSpec. Raises SpecError."""
    if not isinstance(data, dict):
        raise SpecError("spec must be a mapping with machine, context, start and states")
    try:
        return ScaffoldSpec.model_validate(data)
    except ValidationError as exc:
        raise SpecError(f"invalid spec: {_format_errors(exc)}") from exc


def load_spec_file(path: Path) -> ScaffoldSpec:
    """Read, parse and validate a spec file. PyYAML availability is checked first."""
    _import_yaml()
    try:
        text = path.read_text(encoding="utf-8")
    except FileNotFoundError as exc:
        raise SpecError(f"spec file {str(path)!r} does not exist") from exc
    except (OSError, UnicodeDecodeError) as exc:
        raise SpecError(f"cannot read spec file {str(path)!r}: {exc}") from exc
    return parse_spec(parse_yaml(text))


# ----- rendering ---------------------------------------------------------------------------


def _default_for(type_name: str) -> str:
    if type_name.endswith(" | None"):
        return "None"
    return _DEFAULTS[type_name]


def _class_block(header: str, body: list[str]) -> str:
    return "\n".join([header, *(body or ["    pass"])])


def _field_lines(fields: Mapping[str, str], *, with_defaults: bool) -> list[str]:
    if with_defaults:
        return [f"    {name}: {ftype} = {_default_for(ftype)}" for name, ftype in fields.items()]
    return [f"    {name}: {ftype}" for name, ftype in fields.items()]


def _from_import(module: str, names: list[str]) -> str:
    line = f"from {module} import {', '.join(names)}"
    if len(line) <= 88:
        return line
    body = "".join(f"    {name},\n" for name in names)
    return f"from {module} import (\n{body})"


def _assemble(doc: str, import_groups: list[list[str]], blocks: list[str]) -> str:
    groups = ["\n".join(group) for group in import_groups if group]
    return f'"""{doc}"""\n\n' + "\n\n".join(groups) + "\n\n\n" + "\n\n\n".join(blocks) + "\n"


def _wait_inputs(spec: ScaffoldSpec) -> dict[str, dict[str, str]]:
    inputs: dict[str, dict[str, str]] = {}
    for entry in spec.states.values():
        if entry.wait is not None:
            inputs.setdefault(entry.wait.input, entry.wait.fields)
    return inputs


def _render_context(spec: ScaffoldSpec) -> str:
    waits = _wait_inputs(spec)
    blocks = [
        _class_block(
            f"class {spec.context.name}(WorkflowContext):",
            [
                "    schema_version: ClassVar[int] = 1",
                *_field_lines(spec.context.fields, with_defaults=True),
            ],
        )
    ]
    for input_name, fields in waits.items():
        blocks.append(
            _class_block(
                f"class {input_name}(BaseModel):", _field_lines(fields, with_defaults=False)
            )
        )
    groups = [
        ["from typing import ClassVar"],
        ["from pydantic import BaseModel"] if waits else [],
        ["from statewalk import WorkflowContext"],
    ]
    doc = f"Context and wait-input models for the {spec.machine} machine. Generated by statewalk scaffold."
    return _assemble(doc, groups, blocks)


def _render_executors(spec: ScaffoldSpec) -> str:
    ctx = spec.context.name
    blocks = []
    for name, entry in spec.states.items():
        if entry.wait is not None:
            continue
        blocks.append(
            "\n".join(
                [
                    "# STUB: replace the body with this state's work; return the updated context.",
                    f"class {_executor_class(name)}(StateExecutor[{ctx}]):",
                    f"    def execute(self, ctx: {ctx}) -> {ctx}:",
                    "        return ctx",
                ]
            )
        )
    groups = [
        ["from statewalk import StateExecutor"],
        [f"from .{spec.machine}_context import {ctx}"],
    ]
    doc = f"Executor stubs for the {spec.machine} machine. Generated by statewalk scaffold."
    return _assemble(doc, groups, blocks)


def _render_routers(spec: ScaffoldSpec) -> str:
    ctx = spec.context.name
    blocks = []
    for entry in spec.states.values():
        if entry.router is None:
            continue
        blocks.append(
            "\n".join(
                [
                    "# STUB: replace with real routing logic. Return one of this state's next names.",
                    f"class {entry.router}(Router[{ctx}]):",
                    f"    def route(self, ctx: {ctx}) -> str:",
                    f'        return "{entry.next[0]}"',
                ]
            )
        )
    groups = [
        ["from statewalk import Router"],
        [f"from .{spec.machine}_context import {ctx}"],
    ]
    doc = f"Router stubs for the {spec.machine} machine. Generated by statewalk scaffold."
    return _assemble(doc, groups, blocks)


def _render_state_call(name: str, entry: StateEntry) -> list[str]:
    if entry.wait is None and not entry.next and entry.router is None:
        return [f'    machine.add_state("{name}", {_executor_class(name)}())']
    if entry.wait is not None:
        lines = [
            "    machine.add_wait(",
            f'        "{name}",',
            f"        input_type={entry.wait.input},",
        ]
    else:
        lines = [
            "    machine.add_state(",
            f'        "{name}",',
            f"        {_executor_class(name)}(),",
        ]
    if entry.next:
        quoted = [f'"{target}"' for target in entry.next]
        comma = "," if len(quoted) == 1 else ""
        lines.append(f"        next=({', '.join(quoted)}{comma}),")
    if entry.router is not None:
        lines.append(f"        router={entry.router}(),")
    lines.append("    )")
    return lines


def _render_machine(spec: ScaffoldSpec) -> str:
    ctx = spec.context.name
    waits = _wait_inputs(spec)
    executors = sorted(_executor_class(n) for n, e in spec.states.items() if e.wait is None)
    routers = sorted({e.router for e in spec.states.values() if e.router is not None})

    lines = [
        f"def build_machine() -> StateMachine[{ctx}]:",
        f'    """Return the {spec.machine} machine. Call validate() before running it."""',
        f"    machine: StateMachine[{ctx}] = StateMachine(",
        f'        "{spec.machine}", context_type={ctx}, start="{spec.start}"',
        "    )",
    ]
    for name, entry in spec.states.items():
        lines.extend(_render_state_call(name, entry))
    lines.append("    return machine")

    local = [
        _from_import(f".{spec.machine}_context", sorted({ctx, *waits})),
        _from_import(f".{spec.machine}_executors", executors),
    ]
    if routers:
        local.append(_from_import(f".{spec.machine}_routers", routers))
    groups = [["from statewalk import StateMachine"], local]
    doc = f"Wiring for the {spec.machine} machine. Generated by statewalk scaffold."
    return _assemble(doc, groups, ["\n".join(lines)])


def render(spec: ScaffoldSpec) -> dict[str, str]:
    """Render the generated modules in memory, keyed by file name. Writes nothing."""
    machine = spec.machine
    files = {
        f"{machine}_context.py": _render_context(spec),
        f"{machine}_executors.py": _render_executors(spec),
        f"{machine}_machine.py": _render_machine(spec),
    }
    if any(entry.router is not None for entry in spec.states.values()):
        files[f"{machine}_routers.py"] = _render_routers(spec)
    return files


# ----- write policy ------------------------------------------------------------------------

_PROJECT_FILES = ("pyproject.toml", "setup.py", "setup.cfg")


@dataclass(frozen=True)
class WriteReport:
    """File names written, skipped (already existed) and overwritten (with force)."""

    written: tuple[str, ...]
    skipped: tuple[str, ...]
    overwritten: tuple[str, ...]


def write_files(rendered: Mapping[str, str], dest: Path, force: bool = False) -> WriteReport:
    """Write rendered files into ``dest``. Existing files are skipped unless ``force``.

    All destination and name checks run before the first write. Raises DestinationError when
    ``dest`` is missing, not a directory, or has no enclosing pyproject.toml, setup.py or
    setup.cfg (``dest`` itself or any ancestor).
    """
    if not dest.exists():
        raise DestinationError(f"destination {str(dest)!r} does not exist")
    if not dest.is_dir():
        raise DestinationError(f"destination {str(dest)!r} is not a directory")
    root = dest.resolve()
    ancestors = (root, *root.parents)
    if not any((d / marker).is_file() for d in ancestors for marker in _PROJECT_FILES):
        raise DestinationError(
            f"destination {str(dest)!r} is not inside a Python project "
            "(no pyproject.toml, setup.py or setup.cfg found in it or any parent)"
        )

    targets: dict[str, Path] = {}
    for name in sorted(rendered):
        if name in ("", ".", "..") or Path(name).name != name:
            raise ScaffoldError(f"refusing to write {name!r}: not a plain file name")
        target = root / name
        if target.resolve().parent != root:
            raise DestinationError(f"refusing to write {name!r} outside {str(dest)!r}")
        if target.is_dir():
            raise DestinationError(f"{str(target)!r} is a directory")
        targets[name] = target

    written: list[str] = []
    skipped: list[str] = []
    overwritten: list[str] = []
    for name, target in targets.items():
        existed = target.is_symlink() or target.exists()
        if existed and not force:
            skipped.append(name)
            continue
        try:
            with target.open("w" if force else "x", encoding="utf-8", newline="\n") as handle:
                handle.write(rendered[name])
        except FileExistsError:
            skipped.append(name)
            continue
        (overwritten if existed else written).append(name)
    return WriteReport(tuple(written), tuple(skipped), tuple(overwritten))
