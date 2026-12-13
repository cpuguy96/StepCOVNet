"""CLI wrapper for PyTorch Stage-2 step selection evaluation."""

from __future__ import annotations

import sys

from stepcovnet.core import wsl_gpu

wsl_gpu.bootstrap_gpu_script("scripts/eval_selection.py")

from stepcovnet.selection import eval as selection_eval

if __name__ == "__main__":
    raise SystemExit(selection_eval.main(sys.argv[1:]))
