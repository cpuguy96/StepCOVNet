#!/usr/bin/env python3
"""CLI wrapper for Stage-2 selection ensemble evaluation."""

from __future__ import annotations

import sys

from stepcovnet.core import wsl_gpu

wsl_gpu.bootstrap_gpu_script("scripts/eval_selection_ensemble.py")

from stepcovnet.selection.ensemble import cli

if __name__ == "__main__":
    raise SystemExit(cli.main(sys.argv[1:]))
