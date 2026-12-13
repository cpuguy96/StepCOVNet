#!/usr/bin/env python3
"""CLI wrapper for Stage-1 ITGPT checkpoint weight souping."""

from __future__ import annotations

import sys

from stepcovnet.core import wsl_gpu

wsl_gpu.bootstrap_gpu_script("scripts/soup_itgpt_checkpoints.py")

from stepcovnet.stage1 import soup_cli

if __name__ == "__main__":
    raise SystemExit(soup_cli.main(sys.argv[1:]))
