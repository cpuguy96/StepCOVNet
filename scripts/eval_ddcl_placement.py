#!/usr/bin/env python
"""CLI wrapper for DDCL ConvLSTM/MERT placement evaluation."""

from __future__ import annotations

import sys

from stepcovnet.core import wsl_gpu

wsl_gpu.bootstrap_gpu_script("scripts/eval_ddcl_placement.py")

from stepcovnet.baselines.ddcl import eval_cli

if __name__ == "__main__":
    raise SystemExit(eval_cli.main(sys.argv[1:]))
