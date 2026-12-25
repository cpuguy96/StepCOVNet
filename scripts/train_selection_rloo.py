#!/usr/bin/env python3
"""CLI launcher for ``stepcovnet.stage2.rloo.train_cli``."""

from __future__ import annotations

import pathlib
import sys

_SRC_DIR = str(pathlib.Path(__file__).resolve().parents[1] / "src")
if _SRC_DIR not in sys.path:
    sys.path.insert(0, _SRC_DIR)

from stepcovnet.stage2.rloo import train_cli as rloo_train_cli  # noqa: E402

if __name__ == "__main__":
    raise SystemExit(rloo_train_cli.main())
