#!/usr/bin/env python3
"""Thin CLI launcher for promoting a generation preset manifest."""

from __future__ import annotations

import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tools.release import promote_champion

if __name__ == "__main__":
    raise SystemExit(promote_champion.main(sys.argv[1:]))
