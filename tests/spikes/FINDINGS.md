# T-002 feasibility findings (F1, F2) — Python 3.10.22

Environment: Python 3.10.22, sqlite3 with SQLite 3.53.1, pydantic 2.14.3.
Run with `uv run --frozen python tests/spikes/f1_sqlite_cas.py` and `uv run --frozen python tests/spikes/f2_schema_hash.py` from the repo root.

## F1 — SQLite compare-and-set with exactly one winner: PASS

Method: `isolation_level=None`, `BEGIN IMMEDIATE`, `UPDATE ... WHERE run_id=? AND revision=?`, rowcount check, `COMMIT`. Four processes each read revision 0, wait at a file barrier, then race.

- Part A: 50/50 iterations gave exactly one winner (`{"lost": 150, "won": 50}`). Final row revision = 1.
- Busy timeout 5000 ms: zero `database is locked` occurrences.
- Busy timeout 0 (probe via `F1_BUSY_MS=0 F1_ITERATIONS=5`): contention surfaces as `sqlite3.OperationalError: database is locked`, from `BEGIN IMMEDIATE` or from setup. Exactly one winner in every iteration still held. Treat as loser or retry.
- Python 3.10's `sqlite3` exception has no `sqlite_errorname`; match on the message text.
- Part B: `journal_mode=WAL` persists in the file. A fresh connection that sets nothing reports `wal`.
- Per-connection, not persisted: `busy_timeout` (fresh connection reads 0) and `synchronous` (fresh connection reads 2 while another connection had set 1). Re-apply on every connection.
- `sqlite3.connect(timeout=N)` sets busy_timeout to N*1000 ms. Set `PRAGMA busy_timeout` explicitly anyway.

## F2 — deterministic schema hash: PASS

Hash: `json.dumps(Model.model_json_schema(), sort_keys=True, separators=(",", ":"))`, model with nested models, Optional fields, lists, dict, Literal, str Enum, default_factory and literal defaults.

- Identical across 20 in-process repeats.
- Identical across 5 child processes with PYTHONHASHSEED 0, 1, 42, 12345, random, and across separate script invocations.
- Example hash observed: `aace8e5a6a632d3e3a1a7eed5f1b8ded593540b3a39b83c81343536388f6f0cc`.

Caveats: `sort_keys` normalises object keys only; avoid building schema inputs from set iteration (not exercised). datetime, UUID and callable defaults were not tested.

## Recommendation

F1 and F2 are not blockers; proceed with the planned SQLite design. Open every connection through one helper that sets `busy_timeout`, `synchronous=FULL` and `journal_mode=WAL`. Map `database is locked` to loser or retry. Re-run the F2 spike if pydantic is upgraded.
