#!/usr/bin/env python3
"""CLI wrapper for offline Stage-2 multi-teacher K4-TTA caching."""

from __future__ import annotations

import sys

from stepcovnet.core import wsl_gpu

wsl_gpu.bootstrap_gpu_script("scripts/cache_selection_teacher_logits.py")

from stepcovnet.selection import teacher_cache_cli

if __name__ == "__main__":
    raise SystemExit(teacher_cache_cli.main(sys.argv[1:]))
