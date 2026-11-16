"""Feasibility spike F1: SQLite compare-and-set under concurrent writers.

Run from repo root:  uv run --frozen python tests/spikes/f1_sqlite_cas.py

Part A: N processes all read revision r, wait at a file barrier, then each runs
        BEGIN IMMEDIATE; UPDATE ... WHERE run_id=? AND revision=<r>; check rowcount; COMMIT/ROLLBACK
        Repeated ITERATIONS times with fresh rows. Exactly one winner per iteration is expected.
Part B: WAL persistence and per-connection pragma behaviour.

Not named test_*.py on purpose: pytest does not collect it.
"""

import json
import os
import shutil
import sqlite3
import subprocess
import sys
import tempfile
import time

ITERATIONS = int(os.environ.get("F1_ITERATIONS", "50"))
WORKERS = 4
BUSY_MS = int(os.environ.get("F1_BUSY_MS", "5000"))  # override to probe SQLITE_BUSY surfacing
BARRIER_TIMEOUT_S = 30.0


def _connect(db_path):
    # isolation_level=None -> autocommit; we issue BEGIN IMMEDIATE explicitly.
    conn = sqlite3.connect(db_path, isolation_level=None, timeout=BUSY_MS / 1000.0)
    conn.execute("PRAGMA busy_timeout = %d" % BUSY_MS)
    conn.execute("PRAGMA synchronous = FULL")
    conn.execute("PRAGMA journal_mode = WAL")
    return conn


def _create_schema(db_path):
    conn = _connect(db_path)
    conn.execute(
        "CREATE TABLE IF NOT EXISTS cas_rows ("
        " run_id TEXT PRIMARY KEY, revision INTEGER NOT NULL, owner INTEGER)"
    )
    conn.close()


def _insert_row(db_path, run_id):
    conn = _connect(db_path)
    conn.execute("INSERT INTO cas_rows (run_id, revision, owner) VALUES (?, 0, NULL)", (run_id,))
    conn.close()


def worker_main(db_path, run_id, barrier_dir):
    """Child process: read revision, wait at barrier, attempt one CAS."""
    pid = os.getpid()
    result = {"pid": pid, "outcome": None, "rowcount": None, "error": None, "error_attr": None}
    try:
        conn = _connect(db_path)
        (read_rev,) = conn.execute(
            "SELECT revision FROM cas_rows WHERE run_id = ?", (run_id,)
        ).fetchone()
        result["read_rev"] = read_rev

        open(os.path.join(barrier_dir, "ready_%d" % pid), "w").close()
        go = os.path.join(barrier_dir, "go")
        deadline = time.time() + BARRIER_TIMEOUT_S
        while not os.path.exists(go):
            if time.time() > deadline:
                raise RuntimeError("barrier timeout")
            time.sleep(0.0005)

        try:
            conn.execute("BEGIN IMMEDIATE")
            cur = conn.execute(
                "UPDATE cas_rows SET revision = ?, owner = ? "
                "WHERE run_id = ? AND revision = ?",
                (read_rev + 1, pid, run_id, read_rev),
            )
            result["rowcount"] = cur.rowcount
            if cur.rowcount == 1:
                conn.execute("COMMIT")
                result["outcome"] = "won"
            else:
                conn.execute("ROLLBACK")
                result["outcome"] = "lost"
        except sqlite3.OperationalError as exc:
            if conn.in_transaction:
                conn.execute("ROLLBACK")
            msg = str(exc)
            result["error"] = msg
            result["error_attr"] = hasattr(exc, "sqlite_errorname")
            if "locked" in msg or "busy" in msg.lower():
                result["outcome"] = "busy"
            else:
                result["outcome"] = "error"
        finally:
            conn.close()
    except Exception as exc:  # report, never hang the parent
        result["outcome"] = "worker_exception"
        result["error"] = "%s: %s" % (type(exc).__name__, exc)
    sys.stdout.write(json.dumps(result) + "\n")
    sys.stdout.flush()
    return 0


def run_part_a(tmp_dir):
    db_path = os.path.join(tmp_dir, "cas.sqlite3")
    _create_schema(db_path)

    outcome_counts = {}
    failures = []
    busy_seen = 0
    error_samples = []
    errattr_seen = None

    for i in range(ITERATIONS):
        run_id = "run-%03d" % i
        _insert_row(db_path, run_id)
        barrier_dir = os.path.join(tmp_dir, "barrier-%03d" % i)
        os.mkdir(barrier_dir)

        procs = []
        for _ in range(WORKERS):
            procs.append(
                subprocess.Popen(
                    [sys.executable, os.path.abspath(__file__), "--worker", db_path, run_id, barrier_dir],
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                    universal_newlines=True,
                )
            )

        # Wait until every worker has read the revision and is parked at the barrier.
        deadline = time.time() + BARRIER_TIMEOUT_S
        while True:
            ready = [f for f in os.listdir(barrier_dir) if f.startswith("ready_")]
            if len(ready) == WORKERS or time.time() > deadline:
                break
            if all(p.poll() is not None for p in procs):  # workers died before the barrier
                break
            time.sleep(0.001)
        open(os.path.join(barrier_dir, "go"), "w").close()

        results = []
        for p in procs:
            out, err = p.communicate(timeout=120)
            line = out.strip().splitlines()
            if p.returncode != 0 or not line:
                failures.append("iter %d: worker rc=%s stderr=%r" % (i, p.returncode, err[-300:]))
                continue
            results.append(json.loads(line[-1]))

        for r in results:
            outcome_counts[r["outcome"]] = outcome_counts.get(r["outcome"], 0) + 1
            if r["outcome"] == "busy":
                busy_seen += 1
            if r.get("error") and len(error_samples) < 5:
                error_samples.append(r["error"])
            if r.get("error") and errattr_seen is None:
                errattr_seen = r.get("error_attr")
            if r.get("read_rev") not in (0, None):
                failures.append("iter %d: read revision %r, expected 0" % (i, r.get("read_rev")))

        winners = [r for r in results if r["outcome"] == "won"]
        if len(winners) != 1:
            failures.append(
                "iter %d: expected exactly 1 winner, got %d (outcomes=%s)"
                % (i, len(winners), [r["outcome"] for r in results])
            )

        conn = _connect(db_path)
        rev, owner = conn.execute(
            "SELECT revision, owner FROM cas_rows WHERE run_id = ?", (run_id,)
        ).fetchone()
        conn.close()
        if winners and (rev != 1 or owner != winners[0]["pid"]):
            failures.append(
                "iter %d: final row revision=%r owner=%r, winner pid=%r"
                % (i, rev, owner, winners[0]["pid"] if winners else None)
            )

    print("Part A: %d iterations x %d workers, busy_timeout=%dms" % (ITERATIONS, WORKERS, BUSY_MS))
    print("Part A: outcome counts = %s" % json.dumps(outcome_counts, sort_keys=True))
    print("Part A: SQLITE_BUSY surfaced to Python = %d time(s)" % busy_seen)
    if error_samples:
        print("Part A: error message samples = %s" % json.dumps(error_samples))
        print("Part A: sqlite_errorname attribute present on 3.10 = %s" % errattr_seen)
    for f in failures[:10]:
        print("Part A failure: " + f)
    ok = not failures and outcome_counts.get("won", 0) == ITERATIONS
    return ok


def run_part_b(tmp_dir):
    db_path = os.path.join(tmp_dir, "pragma.sqlite3")
    ok = True

    # Connection 1 sets WAL, busy_timeout and synchronous explicitly.
    c1 = sqlite3.connect(db_path, isolation_level=None)
    mode = c1.execute("PRAGMA journal_mode = WAL").fetchone()[0]
    c1.execute("PRAGMA busy_timeout = 5000")
    c1.execute("PRAGMA synchronous = NORMAL")
    c1.execute("CREATE TABLE t (x INTEGER)")
    c1_busy = c1.execute("PRAGMA busy_timeout").fetchone()[0]
    c1_sync = c1.execute("PRAGMA synchronous").fetchone()[0]
    c1.close()
    print("Part B: conn1 set journal_mode -> %r, busy_timeout=%d, synchronous=%d" % (mode, c1_busy, c1_sync))
    ok &= mode == "wal"

    # Connection 2 does NOT set anything.
    # timeout=0 so Python's own default (5.0s -> busy_timeout 5000) does not mask the check.
    c2 = sqlite3.connect(db_path, isolation_level=None, timeout=0)
    c2_mode = c2.execute("PRAGMA journal_mode").fetchone()[0]
    c2_busy = c2.execute("PRAGMA busy_timeout").fetchone()[0]
    c2_sync = c2.execute("PRAGMA synchronous").fetchone()[0]
    print("Part B: conn2 (fresh, nothing set, timeout=0) journal_mode=%r busy_timeout=%d synchronous=%d"
          % (c2_mode, c2_busy, c2_sync))
    ok &= c2_mode == "wal"          # persisted in file
    ok &= c2_busy == 0              # per-connection, not persisted
    ok &= c2_sync == 2              # per-connection, not persisted (default FULL)
    print("Part B: -wal file present while a connection is open = %s" % os.path.exists(db_path + "-wal"))
    c2.close()

    # Show what an unconfigured connection does while another holds the write lock.
    holder = sqlite3.connect(db_path, isolation_level=None)
    holder.execute("BEGIN IMMEDIATE")
    unconfigured = sqlite3.connect(db_path, isolation_level=None, timeout=0)
    t0 = time.time()
    try:
        unconfigured.execute("BEGIN IMMEDIATE")
        blocked = "no error"
    except sqlite3.OperationalError as exc:
        blocked = "OperationalError: %s" % exc
    elapsed = time.time() - t0
    unconfigured.close()
    holder.execute("ROLLBACK")
    holder.close()
    print("Part B: busy_timeout=0 writer while lock held -> %s after %.3fs" % (blocked, elapsed))

    # Also confirm sqlite3.connect(timeout=...) is what sets busy_timeout on a new connection.
    c3 = sqlite3.connect(db_path, isolation_level=None, timeout=2.5)
    c3_busy = c3.execute("PRAGMA busy_timeout").fetchone()[0]
    c3.close()
    print("Part B: sqlite3.connect(timeout=2.5) -> busy_timeout=%d ms" % c3_busy)
    ok &= c3_busy == 2500

    return ok


def main():
    if len(sys.argv) > 1 and sys.argv[1] == "--worker":
        return worker_main(sys.argv[2], sys.argv[3], sys.argv[4])

    print("Python %s, sqlite3 module sqlite_version=%s" % (sys.version.split()[0], sqlite3.sqlite_version))
    tmp_dir = tempfile.mkdtemp(prefix="statewalk-f1-")
    try:
        a_ok = run_part_a(tmp_dir)
        print("F1 Part A: %s" % ("PASS" if a_ok else "FAIL"))
        b_ok = run_part_b(tmp_dir)
        print("F1 Part B: %s" % ("PASS" if b_ok else "FAIL"))
        overall = a_ok and b_ok
        print("F1 RESULT: %s" % ("PASS" if overall else "FAIL"))
        return 0 if overall else 1
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


if __name__ == "__main__":
    sys.exit(main())
