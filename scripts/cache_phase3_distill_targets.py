#!/usr/bin/env python3
"""CLI launcher for ``stepcovnet.stage2.aleatoric_kd_cache_cli``."""

from __future__ import annotations

import pathlib
import sys

_SRC_DIR = str(pathlib.Path(__file__).resolve().parents[1] / "src")
if _SRC_DIR not in sys.path:
    sys.path.insert(0, _SRC_DIR)

from stepcovnet.core import wsl_gpu  # noqa: E402

if __name__ == "__main__":
    wsl_gpu.bootstrap_gpu_script("scripts/cache_phase3_distill_targets.py")

from stepcovnet.stage2 import aleatoric_kd_cache_cli  # noqa: E402

if __name__ == "__main__":
    raise SystemExit(aleatoric_kd_cache_cli.main(sys.argv[1:]))
