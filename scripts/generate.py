#!/usr/bin/env python3
"""CLI wrapper for generating StepMania charts from audio files."""

from __future__ import annotations

import sys

from stepcovnet.core import wsl_gpu

wsl_gpu.bootstrap_gpu_script("scripts/generate.py")

from stepcovnet.generator import cli

if __name__ == "__main__":
    raise SystemExit(cli.main(sys.argv[1:]))
