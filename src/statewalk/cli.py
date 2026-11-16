"""Command-line front end for statewalk. Currently one subcommand: ``scaffold``.

Nothing in the runtime imports this module. PyYAML is only imported lazily by the scaffold
loader, so the rest of the CLI works without the ``scaffold`` extra.

Exit codes: 0 success, 1 unexpected error, 2 invalid spec or arguments, 3 destination missing
or not inside a Python project, 4 PyYAML not installed.
"""

from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence
from pathlib import Path

from statewalk.scaffold import (
    DestinationError,
    SpecError,
    WriteReport,
    YamlUnavailableError,
    load_spec_file,
    render,
    write_files,
)

__all__ = ["main"]

EXIT_OK = 0
EXIT_UNEXPECTED = 1
EXIT_INVALID = 2
EXIT_DESTINATION = 3
EXIT_NO_YAML = 4


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="statewalk",
        description="Command-line tools for statewalk projects.",
    )
    subparsers = parser.add_subparsers(dest="command", metavar="COMMAND", required=True)
    scaffold = subparsers.add_parser(
        "scaffold",
        help="generate workflow modules from a YAML spec into an existing package",
        description=(
            "Generate workflow modules from a YAML spec. DIR must already exist inside a "
            "Python project. Existing files are skipped unless --force is given. Nothing is "
            "written if the spec is invalid."
        ),
    )
    scaffold.add_argument("spec", type=Path, metavar="SPEC", help="path to the YAML spec file")
    scaffold.add_argument(
        "--dest",
        type=Path,
        required=True,
        metavar="DIR",
        help="existing package directory where the generated files are written",
    )
    scaffold.add_argument(
        "--force",
        action="store_true",
        help="overwrite files that already exist in DIR",
    )
    return parser


def _print_error(message: str) -> None:
    print(f"statewalk: error: {message}", file=sys.stderr)


def _print_report(dest: Path, report: WriteReport) -> None:
    for name in report.written:
        print(f"written:     {dest / name}")
    for name in report.overwritten:
        print(f"overwritten: {dest / name}")
    for name in report.skipped:
        print(f"skipped:     {dest / name} (already exists)")
    if report.skipped:
        print("note: skipped files were not changed; use --force to overwrite them")
    print(
        f"summary: {len(report.written)} written, {len(report.skipped)} skipped, "
        f"{len(report.overwritten)} overwritten"
    )


def _run_scaffold(args: argparse.Namespace) -> int:
    spec = load_spec_file(args.spec)
    rendered = render(spec)
    report = write_files(rendered, args.dest, force=args.force)
    _print_report(args.dest, report)
    return EXIT_OK


def main(argv: Sequence[str] | None = None) -> int:
    """Run the statewalk CLI and return the process exit code.

    ``argv`` defaults to ``sys.argv[1:]``. Usage errors and ``--help`` return the code argparse
    would have exited with.
    """
    parser = _build_parser()
    try:
        args = parser.parse_args(None if argv is None else list(argv))
    except SystemExit as exc:
        code = exc.code
        if code is None:
            return EXIT_OK
        return code if isinstance(code, int) else EXIT_INVALID

    try:
        return _run_scaffold(args)
    except YamlUnavailableError as exc:
        _print_error(str(exc))
        return EXIT_NO_YAML
    except SpecError as exc:
        _print_error(str(exc))
        return EXIT_INVALID
    except DestinationError as exc:
        _print_error(str(exc))
        return EXIT_DESTINATION
    except Exception as exc:  # noqa: BLE001 - top-level catch-all for exit code 1
        _print_error(f"unexpected error ({type(exc).__name__}): {exc}")
        return EXIT_UNEXPECTED
