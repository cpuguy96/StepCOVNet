"""Pytest configuration shared by the whole suite."""

from __future__ import annotations

import contextlib
import os

import pytest

_HEAVY_NODEID_PREFIXES = (
    "tests/itgpt/arch_families_test.py",
    "tests/itgpt/new_arch_families_test.py",
    "tests/selection/perf_pr32_test.py",
    "tests/itgpt/tpu_compile_test.py",
    "tests/itgpt/transient_novelty_test.py",
    "tests/selection/perf_pr35_test.py",
    "tests/selection/perf_pr29_test.py",
    "tests/selection/k4_ddcl_test.py",
    "tests/itgpt/spectral48_test.py",
    "tests/itgpt/global_song_style_test.py",
)


def pytest_collection_modifyitems(items: list[pytest.Item]) -> None:
    """Interleave heavy compile tests across worksteal buckets deterministically."""
    heavy = [it for it in items if it.nodeid.startswith(_HEAVY_NODEID_PREFIXES)]
    light = [it for it in items if not it.nodeid.startswith(_HEAVY_NODEID_PREFIXES)]
    if not heavy or not light:
        return
    n_buckets = 12
    buckets: list[list[pytest.Item]] = [[] for _ in range(n_buckets)]
    for idx, it in enumerate(heavy):
        buckets[idx % n_buckets].append(it)
    for idx, it in enumerate(light):
        buckets[idx % n_buckets].append(it)
    items[:] = [it for bucket in buckets for it in bucket]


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
