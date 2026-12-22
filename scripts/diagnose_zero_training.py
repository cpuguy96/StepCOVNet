#!/usr/bin/env python3
"""CLI launcher for ``stepcovnet.stage1.zero_training_cli``."""

from __future__ import annotations

import pathlib
import sys

_SRC_DIR = str(pathlib.Path(__file__).resolve().parents[1] / "src")
if _SRC_DIR not in sys.path:
    sys.path.insert(0, _SRC_DIR)

from stepcovnet.core import wsl_gpu  # noqa: E402

wsl_gpu.bootstrap_gpu_script("scripts/diagnose_zero_training.py")

from stepcovnet.stage1 import zero_training_cli  # noqa: E402

if __name__ == "__main__":
    raise SystemExit(zero_training_cli.main())
