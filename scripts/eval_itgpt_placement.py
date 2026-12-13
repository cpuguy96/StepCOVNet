#!/usr/bin/env python
"""CLI wrapper for ITGPT hierarchical placement evaluation."""

from __future__ import annotations

import sys

from stepcovnet.core import wsl_gpu

wsl_gpu.bootstrap_gpu_script("scripts/eval_itgpt_placement.py")

from stepcovnet.stage1 import eval_cli

if __name__ == "__main__":
    raise SystemExit(eval_cli.main(sys.argv[1:]))
