#!/usr/bin/env python
"""CLI wrapper for caching blended Stage-1 teacher slot probabilities."""

from __future__ import annotations

import sys

from stepcovnet.core import wsl_gpu

wsl_gpu.bootstrap_gpu_script("scripts/cache_stage1_teacher_probs.py")

from stepcovnet.stage1 import teacher_cache

if __name__ == "__main__":
    raise SystemExit(teacher_cache.main(sys.argv[1:]))
