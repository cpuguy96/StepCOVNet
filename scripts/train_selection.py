"""CLI wrapper for PyTorch Stage-2 step selection training."""

from __future__ import annotations

import sys

from stepcovnet.core import wsl_gpu

wsl_gpu.bootstrap_gpu_script("scripts/train_selection.py")

from stepcovnet.selection import train

if __name__ == "__main__":
    raise SystemExit(train.main(sys.argv[1:]))
