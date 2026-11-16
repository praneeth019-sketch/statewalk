"""Shared pytest fixtures and the acceptance-criteria report hook."""

from __future__ import annotations

import itertools
from collections.abc import Callable
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import pytest


class FakeClock:
    """Deterministic aware-UTC clock; call it to read the current time."""

    def __init__(self, start: datetime | None = None) -> None:
        if start is None:
            start = datetime(2026, 1, 1, tzinfo=timezone.utc)
        if start.tzinfo is None:
            raise ValueError("FakeClock requires an aware datetime")
        self._now = start.astimezone(timezone.utc)

    def __call__(self) -> datetime:
        return self._now

    def advance(self, delta: timedelta) -> None:
        self._now = self._now + delta

    def set(self, value: datetime) -> None:
        if value.tzinfo is None:
            raise ValueError("FakeClock requires an aware datetime")
        self._now = value.astimezone(timezone.utc)


@pytest.fixture
def clock() -> FakeClock:
    return FakeClock()


@pytest.fixture(params=["memory", "sqlite"])
def store(request: pytest.FixtureRequest, tmp_path: Path) -> Any:
    """Yield each store implementation; skip a variant whose class is not built yet."""
    if request.param == "memory":
        try:
            from statewalk.store import InMemoryStore
        except ImportError:
            pytest.skip("not implemented yet")
        return InMemoryStore()
    try:
        from statewalk.store import SQLiteStore
    except ImportError:
        pytest.skip("not implemented yet")
    return SQLiteStore(tmp_path / "runs.db")


@pytest.fixture
def run_id() -> Callable[[], str]:
    """Factory returning unique, readable run ids (run-0001, run-0002, ...)."""
    counter = itertools.count(1)

    def _next() -> str:
        return f"run-{next(counter):04d}"

    return _next


def pytest_addoption(parser: pytest.Parser) -> None:
    parser.addoption(
        "--ac-report",
        action="store_true",
        default=False,
        help="print a table mapping acceptance-criteria ids to tests carrying @pytest.mark.ac",
    )


def pytest_collection_modifyitems(config: pytest.Config, items: list[pytest.Item]) -> None:
    if not config.getoption("--ac-report"):
        return
    mapping: dict[str, list[str]] = {}
    for item in items:
        marker = item.get_closest_marker("ac")
        if marker is None or not marker.args:
            continue
        mapping.setdefault(str(marker.args[0]), []).append(item.nodeid)
    writer = config.get_terminal_writer()
    writer.sep("-", "acceptance criteria report")
    if not mapping:
        writer.line("no tests carry @pytest.mark.ac")
        return
    width = max(len(ac_id) for ac_id in mapping)
    for ac_id in sorted(mapping):
        for index, nodeid in enumerate(mapping[ac_id]):
            label = ac_id if index == 0 else ""
            writer.line(f"{label:<{width}}  {nodeid}")
