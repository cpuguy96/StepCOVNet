"""Pytest configuration shared by the whole suite."""

from __future__ import annotations

import contextlib
import os

# Several tests import a module under scripts/ to exercise its helpers. Those
# scripts call wsl_gpu.bootstrap_gpu_script at import time, which re-execs the
# interpreter inside WSL and raises SystemExit, aborting collection on any
# machine where WSL is available. Tests only cover CPU code paths.
os.environ.setdefault("STEPCOVNET_NO_WSL", "1")

with contextlib.suppress(ImportError, RuntimeError):
    import torch

    # Tiny CPU test tensors run faster without multi-thread OpenMP barriers and
    # avoid oversubscribing CPU cores when running under pytest-xdist.
    torch.set_num_threads(1)
