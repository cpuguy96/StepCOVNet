#!/usr/bin/env python3
"""CLI wrapper for Stage-2 selection checkpoint weight souping."""

from __future__ import annotations

import sys

from stepcovnet.core import wsl_gpu

wsl_gpu.bootstrap_gpu_script("scripts/soup_selection_checkpoints.py")

from stepcovnet.selection import soup

if __name__ == "__main__":
    raise SystemExit(soup.main(sys.argv[1:]))
