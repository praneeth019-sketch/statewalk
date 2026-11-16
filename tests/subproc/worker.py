"""Child-process entry point for the cross-process tests.

Run as ``python -m tests.subproc.worker COMMAND --db PATH --run ID [options]`` with the
repository root as the working directory. Definitions come from ``tests.subproc.defs``.

Commands: ``start`` (Runner.run), ``resume`` (Runner.resume), ``get`` (Runner.get_run).

Output: one JSON object on the last line of stdout.

Exit codes:
  0  success; JSON has ``"ok": true``
  1  simulated crash (os._exit inside an executor); no output
  2  StatewalkError; JSON has ``"ok": false`` and ``"error"`` = the exception class name
  3  any other exception; traceback on stderr
  4  a file barrier timed out; JSON has ``"ok": false`` and ``"error": "BarrierTimeout"``
"""

from __future__ import annotations

import argparse
import json
import sys
import traceback
from collections.abc import Callable, Sequence
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from statewalk import Runner, RunResult, SQLiteStore, StatewalkError
from tests.subproc import defs

EXIT_OK = 0
EXIT_STATEWALK_ERROR = 2
EXIT_UNEXPECTED = 3
EXIT_BARRIER_TIMEOUT = 4


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="tests.subproc.worker")
    parser.add_argument("command", choices=["start", "resume", "get"])
    parser.add_argument("--db", required=True)
    parser.add_argument("--run", required=True)
    parser.add_argument("--machine", default="gate")
    parser.add_argument("--variant", default="base", choices=sorted(defs.CONTEXT_VARIANTS))
    parser.add_argument("--clock", help="fixed aware ISO-8601 time; default is the real clock")
    parser.add_argument("--input", help="resume input as a JSON value")
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--crash", action="store_true", help="linear machine: b calls os._exit")
    parser.add_argument("--hold-entered", help="blocking machine: file created on entry to work")
    parser.add_argument("--hold-release", help="blocking machine: work waits for this file")
    parser.add_argument("--barrier", help="directory for the resume race barrier")
    parser.add_argument("--barrier-count", type=int, default=2)
    return parser


def _clock(value: str | None) -> Callable[[], datetime]:
    if value is None:
        return lambda: datetime.now(timezone.utc)
    fixed = datetime.fromisoformat(value)
    if fixed.tzinfo is None:
        raise SystemExit("--clock needs a timezone-aware ISO-8601 value")
    return lambda: fixed


def _runner(args: argparse.Namespace) -> Runner[Any]:
    hold = None
    if args.hold_entered is not None and args.hold_release is not None:
        hold = (Path(args.hold_entered), Path(args.hold_release))
    machine = defs.build_machine(
        args.machine,
        ctx_type=defs.CONTEXT_VARIANTS[args.variant],
        crash=args.crash,
        hold=hold,
    )
    runner: Runner[Any] = Runner(machine, SQLiteStore(args.db), clock=_clock(args.clock))
    if args.barrier is not None:
        barrier_dir, count = Path(args.barrier), args.barrier_count
        # Test-only seam (AC-017): both resumes read the row before either commits.
        runner._after_read_hook = lambda _row: defs.wait_for_peers(barrier_dir, count)
    return runner


def _result(result: RunResult[Any]) -> dict[str, Any]:
    return {
        "ok": True,
        "run_id": result.run_id,
        "status": result.status.value,
        "position": result.position,
        "expects": result.expects,
        "error": None if result.error is None else result.error.model_dump(mode="json"),
        "context": result.context.model_dump(mode="json"),
    }


def _execute(args: argparse.Namespace) -> dict[str, Any]:
    runner = _runner(args)
    if args.command == "start":
        return _result(runner.run(args.run, defs.CONTEXT_VARIANTS[args.variant]()))
    if args.command == "resume":
        supplied = None if args.input is None else json.loads(args.input)
        return _result(runner.resume(args.run, supplied, force=args.force))
    info = runner.get_run(args.run)
    return {"ok": True, "info": info.model_dump(mode="json")}


def _emit(payload: dict[str, Any]) -> None:
    sys.stdout.write(json.dumps(payload, sort_keys=True) + "\n")
    sys.stdout.flush()


def main(argv: Sequence[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    try:
        payload = _execute(args)
    except defs.BarrierTimeout as exc:
        _emit({"ok": False, "error": "BarrierTimeout", "message": str(exc)})
        return EXIT_BARRIER_TIMEOUT
    except StatewalkError as exc:
        _emit({"ok": False, "error": type(exc).__name__, "message": str(exc)})
        return EXIT_STATEWALK_ERROR
    except Exception:  # noqa: BLE001 - every unexpected failure is reported with exit 3
        traceback.print_exc(file=sys.stderr)
        return EXIT_UNEXPECTED
    _emit(payload)
    return EXIT_OK


if __name__ == "__main__":
    raise SystemExit(main())
