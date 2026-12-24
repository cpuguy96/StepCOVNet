"""Pytest configuration shared by the whole suite."""

from __future__ import annotations

import atexit
import contextlib
import os
import pathlib
import tempfile
from collections.abc import Sequence

import pytest


def _rotated_shard_index(idx: int, shard_count: int) -> int:
    """Map an item index to a 0-based shard using cyclic row-shift rotation.

    Shifting each row of ``shard_count`` items by ``row`` guarantees that
    fixed-stride parametrized test families (e.g., 4-architecture parametrized
    matrices on 4 CI shards) cycle uniformly across all shards instead of
    repeatedly hitting a subset.

    Args:
        idx: 0-based index of the test item within its bucket list.
        shard_count: Total number of shards (``> 1``).

    Returns:
        0-based target shard index in ``0 .. shard_count - 1``.
    """
    row, col = divmod(idx, shard_count)
    return (col + row) % shard_count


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
    n_buckets: int = 12,
    shard_index: int = 0,
    shard_count: int = 0,
) -> list[pytest.Item]:
    """Shard items deterministically and interleave across xdist buckets."""
    selected = list(items)
    if shard_count > 1:
        if not (1 <= shard_index <= shard_count):
            raise pytest.UsageError(
                f"--shard-index must be in 1..{shard_count}, got {shard_index}"
            )
        selected = [
            it
            for idx, it in enumerate(selected)
            if _rotated_shard_index(idx, shard_count) == shard_index - 1
        ]
    elif shard_count == 1 and shard_index not in (0, 1):
        raise pytest.UsageError(
            f"--shard-index must be 1 when --shard-count=1, got {shard_index}"
        )

    if not selected or n_buckets <= 1:
        return selected

    buckets: list[list[pytest.Item]] = [[] for _ in range(n_buckets)]
    for idx, it in enumerate(selected):
        buckets[idx % n_buckets].append(it)
    return [it for bucket in buckets for it in bucket]


def pytest_collection_modifyitems(
    config: pytest.Config, items: list[pytest.Item]
) -> None:
    """Apply optional CI sharding and interleave collected tests across workers."""
    shard_index = int(config.getoption("--shard-index"))
    shard_count = int(config.getoption("--shard-count"))
    n_buckets = 4 if shard_count > 1 else 12
    items[:] = partition_and_interleave_items(
        items,
        n_buckets=n_buckets,
        shard_index=shard_index,
        shard_count=shard_count,
    )


# Several tests import CLI modules or scripts that call wsl_gpu.bootstrap_gpu_script,
# which re-execs the interpreter inside WSL (raising SystemExit or calling
# os.execvp) when run outside wsl_gpu_env.sh. Tests only cover CPU code paths.
os.environ.setdefault("STEPCOVNET_NO_WSL", "1")
os.environ.setdefault("STEPCOVNET_WSL_GPU_ENV", "1")

# Isolate disk caches (mert_beats_cache, selection_aux_cache, beat_hmm_cache)
# into a per-process temp dir so pytest never pollutes ~/.cache/stepcovnet/,
# even when the host explicitly exports XDG_CACHE_HOME=~/.cache or runs xdist.
_existing_xdg = os.environ.get("XDG_CACHE_HOME", "").strip()
_default_user_cache = (pathlib.Path.home() / ".cache").resolve(strict=False)
_needs_xdg_isolation = (
    not _existing_xdg
    or pathlib.Path(_existing_xdg).expanduser().resolve(strict=False)
    == _default_user_cache
    or bool(os.environ.get("PYTEST_XDIST_WORKER"))
)
if _needs_xdg_isolation:
    _PYTEST_XDG_CACHE_DIR = tempfile.TemporaryDirectory(
        prefix="stepcovnet_pytest_cache_",
        ignore_cleanup_errors=True,
    )
    atexit.register(_PYTEST_XDG_CACHE_DIR.cleanup)
    os.environ["XDG_CACHE_HOME"] = _PYTEST_XDG_CACHE_DIR.name

# Isolate Numba's disk cache (.nbc/.nbi) per pytest process / xdist worker so
# parallel workers on a fresh venv (e.g. GitHub Actions) never race writing or
# loading LLVM object files in shared site-packages/librosa/**/__pycache__/.
_existing_numba_cache = os.environ.get("NUMBA_CACHE_DIR", "").strip()
if not _existing_numba_cache or bool(os.environ.get("PYTEST_XDIST_WORKER")):
    _numba_cache_dir = (
        pathlib.Path(os.environ["XDG_CACHE_HOME"].strip()).expanduser() / "numba"
    )
    _numba_cache_dir.mkdir(parents=True, exist_ok=True)
    os.environ["NUMBA_CACHE_DIR"] = str(_numba_cache_dir)

with contextlib.suppress(ImportError, RuntimeError):
    import torch

    # Tiny CPU test tensors run faster without multi-thread OpenMP barriers and
    # avoid oversubscribing CPU cores when running under pytest-xdist.
    torch.set_num_threads(1)

    # Warm TorchDynamo's C-binding rule lookup table before any test runs so
    # tests that temporarily mock torch.zeros cannot poison lazy initialization
    # for downstream torch.compile(..., fullgraph=True) checks in the same worker.
    with contextlib.suppress(ImportError, AttributeError, RuntimeError):
        from torch._dynamo import trace_rules as _dynamo_trace_rules

        _dynamo_trace_rules.lookup(torch.zeros)
