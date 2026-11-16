"""Feasibility spike F2: is json.dumps(Model.model_json_schema(), sort_keys=True) deterministic?

Run from repo root:  uv run --frozen python tests/spikes/f2_schema_hash.py

Checks:
  1. Same process, repeated schema generation -> identical bytes.
  2. Separate child processes with different PYTHONHASHSEED values -> identical sha256.
Not named test_*.py on purpose: pytest does not collect it.
"""

import enum
import hashlib
import json
import os
import subprocess
import sys
from typing import Dict, List, Literal, Optional

import pydantic
from pydantic import BaseModel, Field

HASH_SEEDS = ["0", "1", "42", "12345", "random"]


class Color(str, enum.Enum):
    RED = "red"
    GREEN = "green"
    BLUE = "blue"


class Address(BaseModel):
    street: str
    city: str
    zip_code: Optional[str] = None
    country: str = "US"


class Tag(BaseModel):
    name: str
    weight: int = 1
    color: Color = Color.GREEN


class Line(BaseModel):
    sku: str
    qty: int = Field(1, ge=1, description="Quantity ordered")
    tags: List[Tag] = Field(default_factory=list)


class Order(BaseModel):
    """Order with nested models, optional fields, lists, and defaults."""

    id: int
    address: Address
    billing: Optional[Address] = None
    previous_addresses: List[Address] = Field(default_factory=list)
    lines: List[Line] = []
    notes: list = ["fragile", "gift"]
    status: Literal["new", "paid", "shipped"] = "new"
    color: Color = Color.RED
    labels: Dict[str, Tag] = {}
    retries: int = 3
    ratio: float = 0.5
    comment: Optional[str] = None


def canonical_schema_bytes():
    schema = Order.model_json_schema()
    return json.dumps(schema, sort_keys=True, separators=(",", ":"))


def child_main():
    text = canonical_schema_bytes()
    print(json.dumps({
        "pid": os.getpid(),
        "hashseed": os.environ.get("PYTHONHASHSEED"),
        "sha256": hashlib.sha256(text.encode("utf-8")).hexdigest(),
        "length": len(text.encode("utf-8")),
    }))
    return 0


def run_child(seed):
    env = dict(os.environ)
    env["PYTHONHASHSEED"] = seed
    out = subprocess.run(
        [sys.executable, os.path.abspath(__file__), "--child"],
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        universal_newlines=True,
        timeout=120,
    )
    if out.returncode != 0:
        raise RuntimeError("child failed rc=%d stderr=%r" % (out.returncode, out.stderr[-500:]))
    return json.loads(out.stdout.strip().splitlines()[-1])


def main():
    if len(sys.argv) > 1 and sys.argv[1] == "--child":
        return child_main()

    print("Python %s, pydantic %s" % (sys.version.split()[0], pydantic.VERSION))

    # 1. Same-process repeat.
    first = canonical_schema_bytes()
    repeats = [canonical_schema_bytes() for _ in range(20)]
    same_process_ok = all(r == first for r in repeats)
    print("Same-process: 21 generations identical = %s (length=%d bytes)"
          % (same_process_ok, len(first.encode("utf-8"))))
    print("Schema sha256 (parent) = %s"
          % hashlib.sha256(first.encode("utf-8")).hexdigest())

    # 2. Separate processes with different hash seeds.
    children = [run_child(seed) for seed in HASH_SEEDS]
    for c in children:
        print("Child pid=%-6d PYTHONHASHSEED=%-6s sha256=%s len=%d"
              % (c["pid"], c["hashseed"], c["sha256"], c["length"]))
    hashes = set(c["sha256"] for c in children)
    parent_hash = hashlib.sha256(first.encode("utf-8")).hexdigest()
    cross_process_ok = len(hashes) == 1 and parent_hash in hashes
    print("Cross-process distinct hashes = %d (parent included: %s)"
          % (len(hashes), parent_hash in hashes))

    print("Excerpt: %s" % first[:160])
    print("F2 Same-process: %s" % ("PASS" if same_process_ok else "FAIL"))
    print("F2 Cross-process: %s" % ("PASS" if cross_process_ok else "FAIL"))
    overall = same_process_ok and cross_process_ok
    print("F2 RESULT: %s" % ("PASS" if overall else "FAIL"))
    return 0 if overall else 1


if __name__ == "__main__":
    sys.exit(main())
