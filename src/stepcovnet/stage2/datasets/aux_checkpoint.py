"""Periodic Mode-B indexed mini-shard checkpoints for Stage-2 aux warmup."""

from __future__ import annotations

import collections.abc
import contextlib
import math
import os
import pathlib
import shutil
import warnings
from typing import Any

import numpy as np
from numpy.lib import format as np_format

from stepcovnet.core import disk_cache
from stepcovnet.stage2 import config
from stepcovnet.stage2.datasets import (
    aux_disk_cache,
    aux_disk_cache_core,
    aux_pooled_budget,
)
from stepcovnet.stage2.datasets import chart as chart_mod

AUX_CHECKPOINT_EVERY_SONGS_ENV_VAR = "STEPCOVNET_AUX_CHECKPOINT_EVERY_SONGS"
DEFAULT_AUX_CHECKPOINT_EVERY_SONGS = 500
_CKPT_MARKER = ".__ckpt_"


def resolve_aux_checkpoint_every_songs() -> int:
    """Resolve periodic aux-warmup checkpoint song interval (0 disables).

    Returns:
        Non-negative song count interval from ``STEPCOVNET_AUX_CHECKPOINT_EVERY_SONGS``,
        defaulting to ``500``.
    """
    raw = os.environ.get(AUX_CHECKPOINT_EVERY_SONGS_ENV_VAR)
    if raw is None or not raw.strip():
        return DEFAULT_AUX_CHECKPOINT_EVERY_SONGS
    stripped = raw.strip()
    try:
        val = int(stripped)
    except ValueError:
        warnings.warn(
            f"Ignoring invalid {AUX_CHECKPOINT_EVERY_SONGS_ENV_VAR}={raw!r}; "
            f"using default {DEFAULT_AUX_CHECKPOINT_EVERY_SONGS}.",
            UserWarning,
            stacklevel=2,
        )
        return DEFAULT_AUX_CHECKPOINT_EVERY_SONGS
    if val < 0:
        warnings.warn(
            f"Ignoring negative {AUX_CHECKPOINT_EVERY_SONGS_ENV_VAR}={raw!r}; "
            f"using default {DEFAULT_AUX_CHECKPOINT_EVERY_SONGS}.",
            UserWarning,
            stacklevel=2,
        )
        return DEFAULT_AUX_CHECKPOINT_EVERY_SONGS
    return val


def checkpoint_shard_stem(cache_key: str, seq: int) -> str:
    """Return shard stem ``<cache_key>.__ckpt_<seq:04d>`` (no leading dot)."""
    return f"{cache_key}{_CKPT_MARKER}{int(seq):04d}"


def list_checkpoint_shards(
    cache_dir: pathlib.Path,
    cache_key: str,
) -> list[pathlib.Path]:
    """Return all temporary checkpoint shard files owned by ``cache_key``."""
    prefix = f"{cache_key}{_CKPT_MARKER}"
    found: list[pathlib.Path] = []
    for suffix in (".core.npz", ".pooled.npy"):
        found.extend(sorted(cache_dir.glob(f"{prefix}*{suffix}")))
    return found


def next_checkpoint_seq(cache_dir: pathlib.Path, cache_key: str) -> int:
    """Return the next unused 1-based checkpoint shard sequence number."""
    prefix = f"{cache_key}{_CKPT_MARKER}"
    max_seq = 0
    for path in list_checkpoint_shards(cache_dir, cache_key):
        tail = path.name[len(prefix) :]
        suffix = ".core.npz" if tail.endswith(".core.npz") else ".pooled.npy"
        tail = tail.removesuffix(suffix)
        if tail.isdigit():
            max_seq = max(max_seq, int(tail))
    return max_seq + 1


def _get_pooled_slice(
    ch: chart_mod.SelectionChart,
    chart_idx: int,
    r_key: int,
    pooled_slice_fn: collections.abc.Callable[[int], np.ndarray | None] | None,
) -> np.ndarray | None:
    """Return pooled audio slice for ``ch`` from chart RAM cache or callback.

    Args:
        ch: Target selection chart.
        chart_idx: Global chart index passed to ``pooled_slice_fn``.
        r_key: Expected audio radius cache key.
        pooled_slice_fn: Optional callback returning pooled slice when streamed.

    Returns:
        Pooled numpy array if available, else ``None``.
    """
    if ch._ddcl_mert_pooled_cache is not None and (
        ch._ddcl_mert_pooled_cache[0] == r_key
    ):
        return ch._ddcl_mert_pooled_cache[1]
    if pooled_slice_fn is not None:
        return pooled_slice_fn(chart_idx)
    return None


def _stream_pooled_shard_from_getter(
    pooled_path: pathlib.Path,
    *,
    tail_shape: tuple[int, ...],
    total_rows: int,
    out_dtype: np.dtype[Any],
    indexed_charts: collections.abc.Sequence[tuple[int, chart_mod.SelectionChart]],
    r_key: int,
    pooled_slice_fn: collections.abc.Callable[[int], np.ndarray | None] | None,
    prefetched: tuple[int, np.ndarray] | None,
) -> bool:
    """Atomically write a Mode-B mini-shard ``.pooled.npy`` one chart at a time.

    Args:
        pooled_path: Destination ``.pooled.npy`` mini-shard path.
        tail_shape: Trailing per-step dimensions shared across all charts.
        total_rows: Total step count across ``indexed_charts``.
        out_dtype: Target output numpy dtype.
        indexed_charts: ``(chart_idx, chart)`` pairs to write sequentially.
        r_key: Expected audio radius cache key.
        pooled_slice_fn: Optional callback returning pooled slice when streamed.
        prefetched: Optional ``(pos, arr)`` for the first non-empty chart slice
            already fetched during budget validation.

    Returns:
        ``True`` if the mini-shard was written atomically, else ``False``.
    """
    expected_shape = (total_rows, *tail_shape)

    def _stream(handle: Any) -> None:
        np_format.write_array_header_2_0(
            handle,
            {
                "descr": np_format.dtype_to_descr(out_dtype),
                "fortran_order": False,
                "shape": expected_shape,
            },
        )
        for pos, (chart_idx, ch) in enumerate(indexed_charts):
            if ch.n_steps <= 0:
                continue
            if prefetched is not None and pos == prefetched[0]:
                arr: np.ndarray | None = prefetched[1]
            else:
                arr = _get_pooled_slice(ch, chart_idx, r_key, pooled_slice_fn)
            if (
                arr is None
                or arr.ndim < 1
                or int(arr.shape[0]) != int(ch.n_steps)
                or tuple(int(d) for d in arr.shape[1:]) != tail_shape
            ):
                raise ValueError("pooled mini-shard slice missing or shape mismatch")
            handle.write(np.ascontiguousarray(arr, dtype=out_dtype).tobytes())
            del arr

    try:
        aux_disk_cache_core._atomic_write(pooled_path, _stream)
    except (OSError, ValueError):
        return False
    return True


def flush_checkpoint_shard(
    cache_dir: pathlib.Path,
    cache_key: str,
    seq: int,
    indexed_charts: collections.abc.Sequence[tuple[int, chart_mod.SelectionChart]],
    dataset_config: config.SelectionDatasetConfig,
    *,
    motif_k: int,
    need_pooled: bool,
    pooled_slice_fn: (collections.abc.Callable[[int], np.ndarray | None] | None) = None,
) -> tuple[bool, bool]:
    """Flush a batch of warmed charts as a Mode-B indexed checkpoint mini-shard.

    Writes ``.pooled.npy`` before ``.core.npz`` so a mid-flush crash never leaves
    an indexed core shard pointing to a missing pooled array.

    Args:
        cache_dir: Target aux cache directory.
        cache_key: Full build SHA-256 cache key.
        seq: Monotonic 1-based mini-shard sequence number.
        indexed_charts: ``(chart_idx, chart)`` tuples to flush.
        dataset_config: Dataset configuration matching the active warmup build.
        motif_k: Effective motif top-k parameter.
        need_pooled: Whether pooled audio windows are required for this build.
        pooled_slice_fn: Optional callback returning pooled array for ``chart_idx``
            when ``StreamingPooledWriter`` owns slices instead of chart RAM cache.

    Returns:
        Tuple ``(core_saved, pooled_saved)``.
    """
    if not indexed_charts:
        return False, False
    stem = checkpoint_shard_stem(cache_key, seq)
    core_path = cache_dir / f"{stem}.core.npz"
    pooled_path = cache_dir / f"{stem}.pooled.npy"
    charts = [ch for _, ch in indexed_charts]
    step_counts = np.asarray([c.n_steps for c in charts], dtype=np.int64)
    r_key = int(dataset_config.audio_radius)

    pooled_saved = False
    if need_pooled:
        out_dtype = aux_disk_cache._expected_pooled_dtype(dataset_config)
        prefetched: tuple[int, np.ndarray] | None = None
        tail_shape: tuple[int, ...] | None = None
        for pos, (chart_idx, ch) in enumerate(indexed_charts):
            if ch.n_steps <= 0:
                continue
            arr = _get_pooled_slice(ch, chart_idx, r_key, pooled_slice_fn)
            if arr is None or arr.ndim < 1 or int(arr.shape[0]) != int(ch.n_steps):
                return False, False
            tail_shape = tuple(int(d) for d in arr.shape[1:])
            prefetched = (pos, arr)
            break
        if tail_shape is None or prefetched is None:
            return False, False
        total_rows = int(step_counts.sum())
        pooled_nbytes = total_rows * math.prod(tail_shape) * out_dtype.itemsize
        max_cache_bytes = aux_pooled_budget.resolve_pooled_cache_max_bytes(
            dataset_config,
            env_var=aux_disk_cache.AUX_CACHE_MAX_GIB_ENV_VAR,
            default_gib=aux_disk_cache.DEFAULT_AUX_CACHE_MAX_GIB,
        )
        try:
            free_bytes = int(shutil.disk_usage(cache_dir).free)
        except OSError:
            free_bytes = 0
        min_free = aux_disk_cache.MIN_POOLED_CACHE_FREE_BYTES
        has_headroom = free_bytes > min_free and free_bytes > (
            pooled_nbytes + 1024 * 1024 * 1024
        )
        fits_budget = (
            has_headroom
            and pooled_nbytes <= max_cache_bytes
            and disk_cache.can_write_to_cache(
                cache_dir,
                pooled_nbytes,
                min_free_bytes=min_free,
                max_bytes=max_cache_bytes,
                suffixes=aux_disk_cache._AUX_CACHE_SUFFIXES,
                free_bytes=free_bytes,
            )
        )
        if fits_budget:
            pooled_saved = _stream_pooled_shard_from_getter(
                pooled_path,
                tail_shape=tail_shape,
                total_rows=total_rows,
                out_dtype=out_dtype,
                indexed_charts=indexed_charts,
                r_key=r_key,
                pooled_slice_fn=pooled_slice_fn,
                prefetched=prefetched,
            )
            if not pooled_saved:
                return False, False
        else:
            prefetched = None
            warnings.warn(
                f"[selection_aux] skipping pooled mini-shard {seq:04d} due to low disk "
                f"free space/budget (free={free_bytes}, need={pooled_nbytes}); "
                "flushing core-only checkpoint.",
                RuntimeWarning,
                stacklevel=2,
            )

    core_saved = aux_disk_cache_core._save_core_bundle(
        core_path,
        stem,
        charts,
        dataset_config,
        motif_k=motif_k,
        step_counts=step_counts,
    )
    if not core_saved and pooled_saved:
        with contextlib.suppress(OSError):
            pooled_path.unlink(missing_ok=True)
        pooled_saved = False
    return core_saved, pooled_saved


def cleanup_checkpoint_shards(cache_dir: pathlib.Path, cache_key: str) -> int:
    """Delete all temporary checkpoint mini-shards owned by ``cache_key``.

    Args:
        cache_dir: Target aux cache directory.
        cache_key: Full build SHA-256 cache key.

    Returns:
        Number of shard files removed.
    """
    removed = 0
    for path in list_checkpoint_shards(cache_dir, cache_key):
        with contextlib.suppress(OSError):
            path.unlink()
            removed += 1
    if removed > 0:
        disk_cache.measure_dir_bytes(
            cache_dir, suffixes=aux_disk_cache._AUX_CACHE_SUFFIXES
        )
    return removed


__all__ = [
    "AUX_CHECKPOINT_EVERY_SONGS_ENV_VAR",
    "DEFAULT_AUX_CHECKPOINT_EVERY_SONGS",
    "checkpoint_shard_stem",
    "cleanup_checkpoint_shards",
    "flush_checkpoint_shard",
    "list_checkpoint_shards",
    "next_checkpoint_seq",
    "resolve_aux_checkpoint_every_songs",
]
