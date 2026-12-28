"""Pytest configuration shared by the whole suite."""

from __future__ import annotations

import atexit
import contextlib
import heapq
import json
import math
import os
import pathlib
import shutil
import tempfile
from collections.abc import Mapping, Sequence

import pytest

_TESTS_ROOT = pathlib.Path(__file__).resolve().parent
_REPO_ROOT = _TESTS_ROOT.parent
_SHARD_WEIGHTS_PATH = _TESTS_ROOT / "ci_shard_weights.json"
_UNWEIGHTED_FILE_BASE_WEIGHT = 0.15
_FILE_FALLBACK_TEST_MULTIPLIER = 4.0
_FILE_SHARD_MAP_KEY: pytest.StashKey[dict[str, int] | None] = pytest.StashKey()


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


def _load_shard_weights(path: pathlib.Path | None = None) -> dict[str, float]:
    """Load optional per-test / per-file CI duration weights for LPT sharding."""
    target = _SHARD_WEIGHTS_PATH if path is None else path
    try:
        raw = json.loads(target.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    if not isinstance(raw, dict):
        return {}
    weights: dict[str, float] = {}
    for key, val in raw.items():
        if (
            isinstance(key, str)
            and isinstance(val, (int, float))
            and not isinstance(val, bool)
        ):
            fval = float(val)
            if math.isfinite(fval) and fval > 0.0:
                weights[key] = fval
    return weights


def _lookup_item_weight(
    nodeid: str, item_weights: Mapping[str, float] | None
) -> float | None:
    """Resolve a positive finite duration weight for ``nodeid`` or its file path."""
    if not item_weights:
        return None
    norm = nodeid.replace("\\", "/")
    raw = item_weights.get(norm)
    if raw is None:
        raw = item_weights.get(norm.split("::", 1)[0])
    if (
        isinstance(raw, (int, float))
        and not isinstance(raw, bool)
        and math.isfinite(float(raw))
        and float(raw) > 0.0
    ):
        return float(raw)
    return None


def _interleave_buckets(
    selected: Sequence[pytest.Item], n_buckets: int
) -> list[pytest.Item]:
    """Interleave ``selected`` items round-robin across ``n_buckets`` buckets."""
    if not selected or n_buckets <= 1:
        return list(selected)
    buckets: list[list[pytest.Item]] = [[] for _ in range(n_buckets)]
    for idx, it in enumerate(selected):
        buckets[idx % n_buckets].append(it)
    return [it for bucket in buckets for it in bucket]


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
    item_weights: Mapping[str, float] | None = None,
) -> list[pytest.Item]:
    """Shard items deterministically (LPT when weights exist) and order for xdist."""
    if shard_count > 1:
        if not (1 <= shard_index <= shard_count):
            raise pytest.UsageError(
                f"--shard-index must be in 1..{shard_count}, got {shard_index}"
            )
    elif shard_count == 1 and shard_index not in (0, 1):
        raise pytest.UsageError(
            f"--shard-index must be 1 when --shard-count=1, got {shard_index}"
        )

    weighted: list[tuple[float, str, int, pytest.Item]] = []
    unweighted: list[pytest.Item] = []
    for idx, it in enumerate(items):
        weight = _lookup_item_weight(it.nodeid, item_weights)
        if weight is not None:
            weighted.append((weight, it.nodeid, idx, it))
        else:
            unweighted.append(it)

    if not weighted:
        selected = list(items)
        if shard_count > 1:
            selected = [
                it
                for idx, it in enumerate(selected)
                if _rotated_shard_index(idx, shard_count) == shard_index - 1
            ]
        return _interleave_buckets(selected, n_buckets)

    weighted.sort(key=lambda entry: (-entry[0], entry[1], entry[2]))

    if shard_count <= 1:
        heavy_first = [entry[3] for entry in weighted]
        return heavy_first + _interleave_buckets(unweighted, n_buckets)

    # Greedy LPT min-heap bin-packing keeps every shard balanced and places the
    # heaviest tests first in each shard for pytest-xdist --dist=worksteal.
    heap: list[tuple[float, int]] = [(0.0, s) for s in range(shard_count)]
    heapq.heapify(heap)
    loads = [0.0] * shard_count
    shards_weighted: list[list[pytest.Item]] = [[] for _ in range(shard_count)]
    for weight, _, _, it in weighted:
        cur_load, shard_i = heapq.heappop(heap)
        shards_weighted[shard_i].append(it)
        next_load = cur_load + weight
        loads[shard_i] = next_load
        heapq.heappush(heap, (next_load, shard_i))

    rank_to_shard = [
        shard_i for _, shard_i in sorted((loads[s], s) for s in range(shard_count))
    ]
    target = shard_index - 1
    target_unweighted = [
        it
        for u_idx, it in enumerate(unweighted)
        if rank_to_shard[_rotated_shard_index(u_idx, shard_count)] == target
    ]
    return shards_weighted[target] + _interleave_buckets(target_unweighted, n_buckets)


def partition_test_files(
    file_paths: Sequence[str],
    *,
    shard_count: int,
    item_weights: Mapping[str, float] | None = None,
) -> dict[str, int]:
    """Assign each test file path to a 0-based shard using greedy LPT bin-packing.

    Pre-sharding at file discovery time via ``pytest_ignore_collect`` avoids
    importing and bytecode-compiling the other ``(shard_count - 1) / shard_count``
    test modules on every CI shard while keeping module-level caches (e.g. AST
    caches in ``import_hygiene_test.py``) localized to a single shard.
    """
    if shard_count <= 1:
        return {p.replace("\\", "/"): 0 for p in file_paths}

    norm_files = sorted({p.replace("\\", "/") for p in file_paths})
    file_loads: dict[str, float] = dict.fromkeys(norm_files, 0.0)
    if item_weights:
        for key, raw_w in item_weights.items():
            if not (
                isinstance(raw_w, (int, float))
                and not isinstance(raw_w, bool)
                and math.isfinite(float(raw_w))
                and float(raw_w) > 0.0
            ):
                continue
            norm_k = key.replace("\\", "/")
            f_key = norm_k.split("::", 1)[0]
            if f_key not in file_loads:
                continue
            if "::" in norm_k:
                file_loads[f_key] += float(raw_w)
            else:
                file_loads[f_key] += float(raw_w) * _FILE_FALLBACK_TEST_MULTIPLIER

    for f in norm_files:
        if file_loads[f] <= 0.0:
            file_loads[f] = _UNWEIGHTED_FILE_BASE_WEIGHT

    heap: list[tuple[float, int]] = [(0.0, s) for s in range(shard_count)]
    heapq.heapify(heap)
    assignment: dict[str, int] = {}
    for f in sorted(norm_files, key=lambda path: (-file_loads[path], path)):
        cur_load, shard_i = heapq.heappop(heap)
        assignment[f] = shard_i
        heapq.heappush(heap, (cur_load + file_loads[f], shard_i))
    return assignment


def _should_use_file_level_sharding(config: pytest.Config, shard_count: int) -> bool:
    """Return True when ``config`` targets the whole ``tests/`` tree for sharding."""
    if shard_count <= 1:
        return False
    raw_args = list(getattr(config, "args", ()) or ())
    if not raw_args:
        return True
    base_dir = pathlib.Path(config.invocation_params.dir)
    for raw in raw_args:
        arg_s = str(raw)
        if "::" in arg_s:
            return False
        candidate = pathlib.Path(arg_s)
        resolved = (
            candidate if candidate.is_absolute() else (base_dir / candidate)
        ).resolve()
        if resolved != _TESTS_ROOT:
            return False
    return True


def pytest_ignore_collect(
    collection_path: pathlib.Path, config: pytest.Config
) -> bool | None:
    """Skip test files assigned to other CI shards before Python imports them."""
    file_map = config.stash.get(_FILE_SHARD_MAP_KEY, None)
    if (
        file_map is None
        or not collection_path.name.endswith("_test.py")
        or not collection_path.is_file()
    ):
        return None
    try:
        rel = collection_path.resolve().relative_to(_REPO_ROOT).as_posix()
    except ValueError:
        return None
    assigned = file_map.get(rel)
    if assigned is None:
        return None
    target = int(config.getoption("--shard-index")) - 1
    return True if assigned != target else None


def pytest_collection_modifyitems(
    config: pytest.Config, items: list[pytest.Item]
) -> None:
    """Apply optional CI sharding and LPT ordering across xdist workers."""
    shard_index = int(config.getoption("--shard-index"))
    shard_count = int(config.getoption("--shard-count"))
    file_map = config.stash.get(_FILE_SHARD_MAP_KEY, None)
    if file_map is not None:
        items[:] = partition_and_interleave_items(
            items,
            n_buckets=4,
            shard_index=0,
            shard_count=0,
            item_weights=_load_shard_weights(),
        )
        return
    n_buckets = 4 if shard_count > 1 else 12
    items[:] = partition_and_interleave_items(
        items,
        n_buckets=n_buckets,
        shard_index=shard_index,
        shard_count=shard_count,
        item_weights=_load_shard_weights(),
    )


# Several tests import CLI modules or scripts that call wsl_gpu.bootstrap_gpu_script,
# which re-execs the interpreter inside WSL (raising SystemExit or calling
# os.execvp) when run outside wsl_gpu_env.sh. Tests only cover CPU code paths.
os.environ.setdefault("STEPCOVNET_NO_WSL", "1")
os.environ.setdefault("STEPCOVNET_WSL_GPU_ENV", "1")
# Keep desktop/CLI tests offline from GitHub preset auto-sync unless explicitly enabled.
os.environ.setdefault("STEPCOVNET_AUTO_UPDATE_PRESETS", "0")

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


def _seed_numba_cache_dir(seed_dir: pathlib.Path, target_dir: pathlib.Path) -> None:
    """Copy precompiled Numba ``.nbi``/``.nbc`` cache files into a worker-private dir."""
    if not seed_dir.is_dir():
        return
    try:
        resolved_seed = seed_dir.resolve()
        resolved_target = target_dir.resolve()
    except OSError:
        return
    if (
        resolved_seed == resolved_target
        or resolved_target.is_relative_to(resolved_seed)
        or resolved_seed.is_relative_to(resolved_target)
    ):
        return
    with contextlib.suppress(OSError):
        shutil.copytree(resolved_seed, resolved_target, dirs_exist_ok=True)


# Isolate Numba's disk cache (.nbc/.nbi) per pytest process / xdist worker so
# parallel workers on a fresh venv (e.g. GitHub Actions) never race writing or
# loading LLVM object files in shared site-packages/librosa/**/__pycache__/.
_existing_numba_cache = os.environ.get("NUMBA_CACHE_DIR", "").strip()
if not _existing_numba_cache or bool(os.environ.get("PYTEST_XDIST_WORKER")):
    _numba_cache_dir = (
        pathlib.Path(os.environ["XDG_CACHE_HOME"].strip()).expanduser() / "numba"
    )
    _numba_cache_dir.mkdir(parents=True, exist_ok=True)
    _numba_cache_seed = os.environ.get("STEPCOVNET_NUMBA_CACHE_SEED", "").strip()
    if _numba_cache_seed:
        _seed_numba_cache_dir(
            pathlib.Path(_numba_cache_seed).expanduser(), _numba_cache_dir
        )
    os.environ["NUMBA_CACHE_DIR"] = str(_numba_cache_dir)


def _is_xdist_controller(config: pytest.Config) -> bool:
    """Return True when running as the pytest-xdist controller (never executes tests)."""
    if hasattr(config, "workerinput"):
        return False
    numproc = getattr(config.option, "numprocesses", None)
    return bool(numproc) and str(numproc) != "0"


def pytest_configure(config: pytest.Config) -> None:
    """Validate CI shard flags, precompute file shards, and configure worker PyTorch."""
    shard_index = int(config.getoption("--shard-index"))
    shard_count = int(config.getoption("--shard-count"))
    if shard_count > 1 and not (1 <= shard_index <= shard_count):
        raise pytest.UsageError(
            f"--shard-index must be in 1..{shard_count}, got {shard_index}"
        )
    if shard_count == 1 and shard_index not in (0, 1):
        raise pytest.UsageError(
            f"--shard-index must be 1 when --shard-count=1, got {shard_index}"
        )

    if _should_use_file_level_sharding(config, shard_count):
        test_files = [
            p.relative_to(_REPO_ROOT).as_posix()
            for p in sorted(_TESTS_ROOT.rglob("*_test.py"))
            if p.is_file()
        ]
        config.stash[_FILE_SHARD_MAP_KEY] = partition_test_files(
            test_files,
            shard_count=shard_count,
            item_weights=_load_shard_weights(),
        )
    else:
        config.stash[_FILE_SHARD_MAP_KEY] = None

    if _is_xdist_controller(config):
        return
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
