#!/usr/bin/env python
"""CLI wrapper for DDCL ConvLSTM step placement training."""

from __future__ import annotations

import sys

from stepcovnet.core import wsl_gpu

wsl_gpu.bootstrap_gpu_script("scripts/train_ddcl_placement.py")

from stepcovnet.baselines.ddcl import train_cli

if __name__ == "__main__":
    raise SystemExit(train_cli.main(sys.argv[1:]))
