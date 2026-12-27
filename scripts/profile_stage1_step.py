"""Thin CLI launcher for Stage-1 CUDA op-level training step profiler."""

from __future__ import annotations

import pathlib
import sys

_SRC_DIR = str(pathlib.Path(__file__).resolve().parents[1] / "src")
if _SRC_DIR not in sys.path:
    sys.path.insert(0, _SRC_DIR)

from stepcovnet.stage1.trainers import profile_step  # noqa: E402

if __name__ == "__main__":
    raise SystemExit(profile_step.main())
