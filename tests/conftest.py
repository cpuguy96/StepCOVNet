"""Pytest configuration shared by the whole suite."""

from __future__ import annotations

import contextlib
import os
from collections.abc import Sequence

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


def pytest_addoption(parser: pytest.Parser) -> None:
    """Register optional CI test-sharding flags."""
    parser.addoption(
        "--shard-index",
        action="store",
        type=int,
        default=0,
        help="1-based CI test shard index when --shard-count > 1.",
    )
    parser.addoption(
        "--shard-count",
        action="store",
        type=int,
        default=0,
        help="Total number of CI test shards (0 or 1 disables sharding).",
    )


def partition_and_interleave_items(
    items: Sequence[pytest.Item],
    *,
    heavy_prefixes: tuple[str, ...] = _HEAVY_NODEID_PREFIXES,
    n_buckets: int = 12,
    shard_index: int = 0,
    shard_count: int = 0,
) -> list[pytest.Item]:
    """Shard items deterministically and interleave heavy compile tests across buckets."""
    heavy = [it for it in items if it.nodeid.startswith(heavy_prefixes)]
    light = [it for it in items if not it.nodeid.startswith(heavy_prefixes)]

    if shard_count > 1:
        if not (1 <= shard_index <= shard_count):
            raise pytest.UsageError(
                f"--shard-index must be in 1..{shard_count}, got {shard_index}"
            )
        heavy = [
            it for idx, it in enumerate(heavy) if idx % shard_count == shard_index - 1
        ]
        light = [
            it for idx, it in enumerate(light) if idx % shard_count == shard_index - 1
        ]
    elif shard_count == 1 and shard_index not in (0, 1):
        raise pytest.UsageError(
            f"--shard-index must be 1 when --shard-count=1, got {shard_index}"
        )

    if not heavy or not light or n_buckets <= 1:
        return [*heavy, *light]

    buckets: list[list[pytest.Item]] = [[] for _ in range(n_buckets)]
    for idx, it in enumerate(heavy):
        buckets[idx % n_buckets].append(it)
    for idx, it in enumerate(light):
        buckets[idx % n_buckets].append(it)
    return [it for bucket in buckets for it in bucket]


def pytest_collection_modifyitems(
    config: pytest.Config, items: list[pytest.Item]
) -> None:
    """Apply optional CI sharding and interleave heavy compile tests across workers."""
    shard_index = int(config.getoption("--shard-index"))
    shard_count = int(config.getoption("--shard-count"))
    n_buckets = 4 if shard_count > 1 else 12
    items[:] = partition_and_interleave_items(
        items,
        n_buckets=n_buckets,
        shard_index=shard_index,
        shard_count=shard_count,
    )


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
