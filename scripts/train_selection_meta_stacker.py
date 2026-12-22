#!/usr/bin/env python3
"""CLI launcher for ``stepcovnet.stacking.meta_stacker_train_cli``."""

from __future__ import annotations

import pathlib
import sys

_SRC_DIR = str(pathlib.Path(__file__).resolve().parents[1] / "src")
if _SRC_DIR not in sys.path:
    sys.path.insert(0, _SRC_DIR)

from stepcovnet.core import wsl_gpu  # noqa: E402

wsl_gpu.bootstrap_gpu_script("scripts/train_selection_meta_stacker.py")

from stepcovnet.stacking import meta_stacker_train_cli  # noqa: E402

if __name__ == "__main__":
    raise SystemExit(meta_stacker_train_cli.main())
