"""Pytest configuration shared by the whole suite."""

from __future__ import annotations

import contextlib
import os
from collections.abc import Sequence

import pytest

_HEAVY_NODEID_PREFIXES = (
    "tests/stage1/arch_families_test.py",
    "tests/stage1/new_arch_families_test.py",
    "tests/stage2/perf_pr32_test.py",
    "tests/stage1/tpu_compile_test.py",
    "tests/stage1/transient_novelty_test.py",
    "tests/stage2/perf_pr35_test.py",
    "tests/stage2/perf_pr29_test.py",
    "tests/stage2/k4_ddcl_test.py",
    "tests/stage1/spectral48_test.py",
    "tests/stage1/global_song_style_test.py",
    "tests/stage2/ddcl_causalmem_test.py",
    "tests/stage2/selection_test.py",
    "tests/docs_integrity_test.py",
    "tests/pytorch/itgpt_trainers_test.py",
    "tests/stage2/perf_pr34_test.py",
    "tests/stacking/ensemble_postproc_test.py",
    "tests/stage1/trainers_test.py",
    "tests/stage1/models_test.py",
    "tests/stacking/seq_meta_stacker_test.py",
    "tests/tools/audit_agent_brain_test.py",
    "tests/stage2/meta_router_mlp_test.py",
    "tests/stage2/aleatoric_kd_test.py",
    "tests/stage2/tpu_speedup_test.py",
    "tests/scripts/colab_run_remote_test.py",
    "tests/stage2/rloo_lora_test.py",
    "tests/stage2/kind_planner_test.py",
    "tests/stage2/freerun_cache_e2e_test.py",
    "tests/stage2/freerun_cache_reset_doublestep_test.py",
    "tests/stage1/teacher_cache_test.py",
    "tests/stage1/arch_families_compile_selfcond_test.py",
    "tests/stage1/trainers_wave2_compat_test.py",
    "tests/stage2/datasets/aux_features_test.py",
    "tests/stage2/perf_rsi_test.py",
    "tests/stage2/causal_memory_head_test.py",
    "tests/stage2/ddc_step_mert_test.py",
    "tests/stage2/evaluation/static_runners_test.py",
    "tests/stage2/offline_kd_speedups_test.py",
)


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
            it
            for idx, it in enumerate(heavy)
            if _rotated_shard_index(idx, shard_count) == shard_index - 1
        ]
        light = [
            it
            for idx, it in enumerate(light)
            if _rotated_shard_index(idx, shard_count) == shard_index - 1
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


# Several tests import CLI modules or scripts that call wsl_gpu.bootstrap_gpu_script,
# which re-execs the interpreter inside WSL (raising SystemExit or calling
# os.execvp) when run outside wsl_gpu_env.sh. Tests only cover CPU code paths.
os.environ.setdefault("STEPCOVNET_NO_WSL", "1")
os.environ.setdefault("STEPCOVNET_WSL_GPU_ENV", "1")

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
