"""Entry point for ``python -m statewalk``."""

from __future__ import annotations

import sys

from statewalk.cli import main

if __name__ == "__main__":
    sys.exit(main())
