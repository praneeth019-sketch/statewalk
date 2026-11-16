# statewalk

Durable, resumable, typed (Pydantic) state machines for Python.

- **Durable:** every step, its context snapshot and each transition are saved in SQLite.
- **Resumable:** a run can pause at a wait state and continue later, from another process on the same host, with typed input.
- **Typed:** the workflow context and each wait state's input are Pydantic models.
- **Synchronous, single host:** no async, no distributed workers, no scheduler, no UI.

Status: version 0.1.0. Not published to PyPI. The API is 0.x with no stability promise.

## Install

statewalk is not on PyPI. Install it with uv from the repository (private for now; anyone who installs it needs read access to `praneeth019-sketch/statewalk`):

```sh
uv add "statewalk @ git+https://github.com/praneeth019-sketch/statewalk"
```

The scaffold CLI needs PyYAML, which is an optional extra:

```sh
uv add "statewalk[scaffold] @ git+https://github.com/praneeth019-sketch/statewalk"
```

statewalk requires Python 3.10 or newer (`requires-python >= 3.10`). Version 0.1.0 is tested on Python 3.10 only. Newer Python versions are not verified.

## Quick start

This file defines an order workflow: validate, pause for approval, then publish or reject. It runs the pause and the resume in two separate processes. Save it as `quickstart.py`:

```python
import subprocess
import sys

from pydantic import BaseModel

from statewalk import (
    Router,
    Runner,
    SQLiteStore,
    StateExecutor,
    StateMachine,
    WorkflowContext,
)

DB_PATH = "orders.db"


class OrderContext(WorkflowContext):
    order_id: str
    amount: float
    approved: bool = False


class ApprovalInput(BaseModel):
    approved: bool


class Validate(StateExecutor[OrderContext]):
    def execute(self, ctx: OrderContext) -> OrderContext:
        return ctx


class ValidateRouter(Router[OrderContext]):
    def route(self, ctx: OrderContext) -> str:
        return "review" if ctx.amount > 0 else "reject"


class Publish(StateExecutor[OrderContext]):
    def execute(self, ctx: OrderContext) -> OrderContext:
        return ctx


class Reject(StateExecutor[OrderContext]):
    def execute(self, ctx: OrderContext) -> OrderContext:
        return ctx


def build_machine() -> StateMachine[OrderContext]:
    machine = StateMachine("orders", context_type=OrderContext, start="validate")
    machine.add_state("validate", Validate(), next=("review", "reject"), router=ValidateRouter())
    machine.add_wait("review", input_type=ApprovalInput, next=("publish",))
    machine.add_state("publish", Publish())
    machine.add_state("reject", Reject())
    return machine


def start() -> None:
    runner = Runner(build_machine(), SQLiteStore(DB_PATH))
    result = runner.run("order-1", OrderContext(order_id="A-1", amount=120.0))
    print(f"start: {result.status.value} at {result.position}")


def resume() -> None:
    runner = Runner(build_machine(), SQLiteStore(DB_PATH))
    result = runner.resume("order-1", ApprovalInput(approved=True))
    print(f"resume: {result.status.value} at {result.position}, approved={result.context.approved}")
    for step in runner.history("order-1").steps:
        print(f"history: {step.seq} {step.kind.value} {step.state}")


if __name__ == "__main__":
    if sys.argv[1:] == ["start"]:
        start()
    elif sys.argv[1:] == ["resume"]:
        resume()
    else:
        # Demo driver: the pause and the resume happen in two separate processes.
        subprocess.run([sys.executable, __file__, "start"], check=True)
        subprocess.run([sys.executable, __file__, "resume"], check=True)
```

Run it:

```sh
uv run --frozen python quickstart.py
```

Expected output:

```text
start: waiting at review
resume: completed at None, approved=True
history: 1 executor validate
history: 2 wait review
history: 3 resume review
history: 4 executor publish
```

The script writes `orders.db` in the current directory. Delete that file before running the script again, because the run id `order-1` already exists and the second run fails.

Concepts used above:

- **Context:** a `WorkflowContext` subclass. It is frozen and JSON-serializable.
- **Executor:** a `StateExecutor` subclass. Its `execute` method takes the context and returns the updated context.
- **Router:** a `Router` subclass. It picks the next state when a state lists more than one `next` state.
- **Wait state:** added with `add_wait`. The run pauses there until `resume` is called with input of the declared model.
- **Store:** `SQLiteStore(path)`. The path is required, and there is no default location.
- **Runner:** starts runs with `run`, continues them with `resume`, and reads them with `history` and `get_run`.

## Scaffold

`statewalk scaffold` generates the context, executor stubs, router stubs and machine wiring from a YAML spec:

```sh
statewalk scaffold SPEC.yaml --dest DIR [--force]
```

`python -m statewalk scaffold ...` works the same way. `DIR` must already exist inside a Python project, which means `DIR` or one of its parents contains `pyproject.toml`, `setup.py` or `setup.cfg`. The generated files use relative imports, so `DIR` must also be importable as a package. The scaffold does not create `__init__.py`.

Example spec:

```yaml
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
```

Field rule: `context.fields` must be the union of every field any state uses. That includes every wait-input field, with an identical type. The scaffold never adds fields to the context and never generates a custom merge. A spec that breaks this rule is rejected with exit code 2.

Generated files are `<machine>_context.py`, `<machine>_executors.py`, `<machine>_machine.py`, and `<machine>_routers.py` when any state has a router. Executor and router bodies are stubs. The executor returns the context unchanged. The router always returns its first `next` state, so replace both before use.

Writing rules:

- Files that already exist in `DIR` are skipped and reported. Existing project files are never edited.
- `--force` overwrites the generated files that already exist in `DIR`.
- A spec that fails validation writes nothing.

Exit codes:

| Code | Meaning |
| --- | --- |
| 0 | Success. Skipped files are reported, not treated as errors. |
| 1 | Unexpected error. |
| 2 | Invalid spec or arguments. |
| 3 | `DIR` is missing or not inside a Python project. |
| 4 | PyYAML is not installed. Install it with `uv add "statewalk[scaffold]"`. |

The `scaffold` extra is needed only for the scaffold command. The runtime does not need PyYAML. Without the extra, the command exits with code 4. For a one-off run, `uv run --with pyyaml statewalk scaffold SPEC.yaml --dest DIR` is an alternative. It was checked with `uv run --isolated --no-dev`, which uses a clean environment: without PyYAML the command exited 4, and with `--with pyyaml` it generated the files and exited 0.

Help output for reference:

```text
usage: statewalk scaffold [-h] --dest DIR [--force] SPEC

options:
  -h, --help  show this help message and exit
  --dest DIR  existing package directory where the generated files are written
  --force     overwrite files that already exist in DIR
```

## Operating statewalk

Read this section before you store real data.

**Plain-text storage.** The store holds the full context and every step snapshot in plain text, and wait inputs are stored as well. There is no encryption and no redaction in 0.1.0. Protect the database file, and keep secrets out of the context. Anyone who can read the SQLite file can read every context. When statewalk creates a new database file on POSIX, it uses mode `0600`. Existing files keep their permissions.

**Executors must be idempotent.** A state may run twice, for example after a crash or after a lease takeover. Make each executor safe to run again.

**Leases.** Each `run` and each `resume` stamps a lease. The default is one hour, set with `Runner(..., lease_duration=timedelta(...))`. Resume on a running run is refused with `RunBusyError` until the lease expires. `resume(run_id, force=True)` overrides this. The lease is not extended between states, so a single process that drives a run for longer than `lease_duration` can have its lease taken over. Choose a `lease_duration` that is longer than the longest stretch a single process will drive. If a process loses its lease, its next write raises `LeaseLostError`. A resume that loses a race with another resume raises `RunBusyError`.

**Failed runs.** When an executor state raises, the run is marked `failed` and the error is stored. `resume(run_id)` runs that state again with no input. When a router raises at a wait state, the run is marked `failed` at that wait state, and resume needs input again.

**Crashed runs.** A run whose process crashed stays `running` until its lease expires, or until `resume(run_id, force=True)` is called.

**Same host only.** The store uses SQLite in WAL mode. All processes that use a database file must run on the same host. Do not put the database on a network filesystem.

**Backups.** statewalk has no backup command. Use SQLite's online backup, or copy the database file while no process has it open. In WAL mode, recent writes can sit in the `-wal` file until they are checkpointed, so copying only the main file while a process is writing can miss data. Backups are the consumer's responsibility.

**No cancel and no delete.** Version 0.1.0 has no way to cancel a run or remove runs. Stored history only grows.

**Duplicate or late resume input.** statewalk does not check that resume input is new. A duplicate sent to a run that has already completed raises `RunNotResumableError`. A duplicate sent while the run waits at a later wait state is applied to that later state. Callers that can receive duplicates must dedupe them.

**Context model changes.** Bump `schema_version` on the context class, as a `ClassVar[int]`, for any change that stored data cannot survive. The runner refuses to resume a run whose stored `schema_version` differs from the class's. The runner also refuses to resume when the context schema changed but `schema_version` did not change, unless the Pydantic version also changed. In that case it logs a warning and resumes. statewalk has no migrations in 0.1.0.

**Machine definition changes.** Resume is refused for runs created from a different machine definition. The machine fingerprint covers the machine name, the start state, and each state's name, kind, successors, whether it has a router, and the name of its wait input model. Renaming the context class also blocks resume. Changing executor or router code does not block resume.

**Logging.** statewalk logs through the standard `logging` logger named `statewalk`. Log messages contain run ids, state names, status values and error type names. They never contain context values.

## Versions and stability

Version 0.1.0 is not published to PyPI. The API is 0.x, and no stability is promised beyond that. Breaking changes can happen between 0.x releases.
