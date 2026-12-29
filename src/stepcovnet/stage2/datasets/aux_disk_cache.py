"""Persistent content-keyed local SSD cache for Stage-2 selection aux/motif/pooled."""

from __future__ import annotations

import contextlib
import ctypes
import gc
import math
import os
import pathlib
import shutil
import threading
import warnings
from collections.abc import Sequence
from typing import Any

import numpy as np
from numpy.lib import format as np_format

from stepcovnet.core import disk_cache
from stepcovnet.stage2 import config
from stepcovnet.stage2.datasets import aux_disk_cache_core as _core
from stepcovnet.stage2.datasets import chart as chart_mod

AUX_CACHE_ENV_VAR = "STEPCOVNET_AUX_CACHE_DIR"
AUX_CACHE_MAX_GIB_ENV_VAR = disk_cache.AUX_CACHE_MAX_GIB_ENV_VAR
DEFAULT_AUX_CACHE_MAX_GIB = disk_cache.DEFAULT_AUX_CACHE_MAX_GIB
_AUX_CACHE_SUFFIXES = (".core.npz", ".pooled.npy")
POOLED_MMAP_ENV_VAR = "STEPCOVNET_POOLED_MMAP"
POOLED_MMAP_PREWARM_ENV_VAR = "STEPCOVNET_POOLED_MMAP_PREWARM"
POOLED_RAM_HEADROOM_GIB_ENV_VAR = "STEPCOVNET_POOLED_RAM_HEADROOM_GIB"
MIN_POOLED_CACHE_FREE_BYTES = 8 * 1024 * 1024 * 1024
_POOLED_RAM_HEADROOM_BYTES = 16 * 1024 * 1024 * 1024
_POOLED_MMAP_MIN_BYTES = 2 * 1024 * 1024 * 1024
_POOLED_MMAP_PREWARM_HEADROOM_BYTES = 8 * 1024 * 1024 * 1024
POOLED_MMAP_POST_EP1_REWARM_HEADROOM_BYTES = 2 * 1024 * 1024 * 1024
_POOLED_MMAP_PREWARM_CHUNK_BYTES = 8 * 1024 * 1024
_POOLED_RAM_LOG_MIN_BYTES = 512 * 1024 * 1024
_CACHE_SCHEMA_VERSION = _core._CACHE_SCHEMA_VERSION
_DISABLE_ENV_VALUES = frozenset({"0", "false", "no", "off", "disable", "disabled"})
_ENABLE_ENV_VALUES = frozenset(
    {"1", "true", "yes", "on", "enable", "enabled", "always"}
)
_ACTIVE_MMAP_LOCK = threading.Lock()
_ACTIVE_POOLED_MMAPS: dict[pathlib.Path, int] = {}
_ACTIVE_PREWARM_THREADS: dict[pathlib.Path, threading.Thread] = {}

_atomic_write = _core._atomic_write
_candidate_source_roots = _core._candidate_source_roots
_load_core_bundle = _core._load_core_bundle
_motif_cache_key = _core._motif_cache_key
_resolve_chart_data_root = _core._resolve_chart_data_root
_resolve_mert_sidecar_path = _core._resolve_mert_sidecar_path
_stat_file = _core._stat_file
build_cache_key = _core.build_cache_key


def _available_ram_bytes() -> int | None:
    """Return available host RAM in bytes, or ``None`` if unavailable."""
    try:
        with pathlib.Path("/proc/meminfo").open(encoding="utf-8") as handle:
            for line in handle:
                if line.startswith("MemAvailable:"):
                    parts = line.split()
                    if len(parts) >= 2:
                        return int(parts[1]) * 1024
    except OSError:
        pass
    try:
        pages = os.sysconf("SC_AVPHYS_PAGES")
        page_size = os.sysconf("SC_PAGE_SIZE")
        if pages > 0 and page_size > 0:
            return int(pages) * int(page_size)
    except (AttributeError, OSError, ValueError):
        pass
    return None


def _pooled_ram_headroom_bytes() -> int:
    """Return host RAM headroom floor for keeping ``.pooled.npy`` in RAM."""
    raw = os.environ.get(POOLED_RAM_HEADROOM_GIB_ENV_VAR)
    if raw is not None:
        stripped = raw.strip()
        if stripped:
            try:
                gib = float(stripped)
            except ValueError:
                gib = float("nan")
            if math.isfinite(gib) and gib >= 0.0:
                return int(gib * float(1024**3))
            warnings.warn(
                f"Ignoring invalid {POOLED_RAM_HEADROOM_GIB_ENV_VAR}={raw!r}; "
                f"using default {_POOLED_RAM_HEADROOM_BYTES / float(1024**3):.1f} GiB.",
                UserWarning,
                stacklevel=2,
            )
    return _POOLED_RAM_HEADROOM_BYTES


def _advise_dontneed(path: pathlib.Path) -> bool:
    """Drop OS page-cache pages for ``path`` via ``POSIX_FADV_DONTNEED``."""
    fadvise = getattr(os, "posix_fadvise", None)
    advice = getattr(os, "POSIX_FADV_DONTNEED", None)
    if fadvise is None or advice is None:
        return False
    try:
        fd = os.open(str(path), os.O_RDONLY)
        try:
            fadvise(fd, 0, 0, int(advice))
        finally:
            os.close(fd)
        return True
    except OSError:
        return False


def _malloc_trim() -> None:
    """Run Python GC and best-effort glibc ``malloc_trim(0)``."""
    gc.collect()
    with contextlib.suppress(OSError, AttributeError):
        ctypes.CDLL("libc.so.6").malloc_trim(0)


def _should_prewarm_mmap_page_cache(
    *,
    size_bytes: int,
    avail_bytes: int | None,
    min_headroom_bytes: int | None = None,
) -> bool:
    """Return True when background sequential page-cache warming is safe and useful.

    Args:
        size_bytes: Size of the ``.pooled.npy`` file in bytes.
        avail_bytes: Available host RAM in bytes, or ``None`` if unavailable.
        min_headroom_bytes: Optional spare RAM floor override in bytes. Defaults
            to ``_POOLED_MMAP_PREWARM_HEADROOM_BYTES`` (pre-compile startup);
            post-Ep 1 rewarm passes ``POOLED_MMAP_POST_EP1_REWARM_HEADROOM_BYTES``
            because model/optimizer/XLA RAM is already resident in steady state.

    Returns:
        ``True`` when sequential background warming should run.
    """
    override = os.environ.get(POOLED_MMAP_PREWARM_ENV_VAR)
    if override is not None:
        low = override.strip().lower()
        if low:
            if low in _DISABLE_ENV_VALUES or low == "never":
                return False
            if low in _ENABLE_ENV_VALUES:
                return size_bytes > 0
            warnings.warn(
                f"Ignoring unrecognized {POOLED_MMAP_PREWARM_ENV_VAR}={override!r}; "
                "falling back to RAM headroom heuristic.",
                UserWarning,
                stacklevel=2,
            )
    headroom = (
        _POOLED_MMAP_PREWARM_HEADROOM_BYTES
        if min_headroom_bytes is None
        else max(0, int(min_headroom_bytes))
    )
    return (
        size_bytes >= _POOLED_MMAP_MIN_BYTES
        and avail_bytes is not None
        and (avail_bytes - size_bytes) >= headroom
    )


def _spawn_mmap_page_cache_prewarm(
    pooled_path: pathlib.Path,
    *,
    size_bytes: int,
    avail_bytes: int | None,
    min_headroom_bytes: int | None = None,
) -> threading.Thread | None:
    """Sequentially warm OS page cache for an mmap'd ``.pooled.npy`` in background.

    Overlaps sequential disk reads with XLA/TorchInductor compilation using one
    reusable 8 MiB buffer. Deduplicates concurrent scans per resolved path.

    Args:
        pooled_path: Path to the validated ``.pooled.npy`` cache file.
        size_bytes: File size in bytes.
        avail_bytes: Available host RAM in bytes, or ``None`` if unavailable.
        min_headroom_bytes: Optional spare RAM floor override in bytes.

    Returns:
        Started daemon thread, or ``None`` if skipped or already running.
    """
    if not _should_prewarm_mmap_page_cache(
        size_bytes=size_bytes,
        avail_bytes=avail_bytes,
        min_headroom_bytes=min_headroom_bytes,
    ):
        return None
    resolved = pooled_path.resolve()
    thread_ref: list[threading.Thread] = []

    def _reader() -> None:
        try:
            buf = bytearray(_POOLED_MMAP_PREWARM_CHUNK_BYTES)
            with contextlib.suppress(OSError), resolved.open("rb") as handle:
                while handle.readinto(buf):
                    pass
        finally:
            with _ACTIVE_MMAP_LOCK:
                if (
                    thread_ref
                    and _ACTIVE_PREWARM_THREADS.get(resolved) is thread_ref[0]
                ):
                    _ACTIVE_PREWARM_THREADS.pop(resolved, None)

    with _ACTIVE_MMAP_LOCK:
        existing = _ACTIVE_PREWARM_THREADS.get(resolved)
        if existing is not None and existing.is_alive():
            return None
        thread = threading.Thread(
            target=_reader,
            name="pooled-mmap-prewarm",
            daemon=True,
        )
        thread_ref.append(thread)
        _ACTIVE_PREWARM_THREADS[resolved] = thread
        try:
            thread.start()
        except Exception:
            _ACTIVE_PREWARM_THREADS.pop(resolved, None)
            raise
    return thread


def rewarm_active_pooled_mmap_if_needed(
    *,
    avail_bytes: int | None = None,
    min_headroom_bytes: int | None = None,
) -> list[pathlib.Path]:
    """Re-run sequential page-cache warming for active mmap'd ``.pooled.npy`` files.

    Re-stats files (pruning deleted entries), accounts for already-live prewarm
    bytes in cumulative RAM headroom, and deduplicates concurrent scans.

    Args:
        avail_bytes: Optional available host RAM override in bytes.
        min_headroom_bytes: Optional spare RAM floor override in bytes.

    Returns:
        List of resolved ``.pooled.npy`` paths for which a rewarm thread started.
    """
    with _ACTIVE_MMAP_LOCK:
        paths = list(_ACTIVE_POOLED_MMAPS.keys())
        live_paths = {p for p, t in _ACTIVE_PREWARM_THREADS.items() if t.is_alive()}
    remaining_avail = _available_ram_bytes() if avail_bytes is None else avail_bytes
    pruned: list[pathlib.Path] = []
    refreshed: dict[pathlib.Path, int] = {}
    idle_items: list[tuple[pathlib.Path, int]] = []
    for path in paths:
        try:
            cur_size = int(path.stat().st_size)
        except OSError:
            pruned.append(path)
            continue
        refreshed[path] = cur_size
        if path in live_paths:
            if remaining_avail is not None:
                remaining_avail -= cur_size
        else:
            idle_items.append((path, cur_size))
    if pruned or refreshed:
        with _ACTIVE_MMAP_LOCK:
            for p in pruned:
                _ACTIVE_POOLED_MMAPS.pop(p, None)
            for p, sz in refreshed.items():
                if p in _ACTIVE_POOLED_MMAPS:
                    _ACTIVE_POOLED_MMAPS[p] = sz
    started: list[pathlib.Path] = []
    for path, cur_size in idle_items:
        if (
            _spawn_mmap_page_cache_prewarm(
                path,
                size_bytes=cur_size,
                avail_bytes=remaining_avail,
                min_headroom_bytes=min_headroom_bytes,
            )
            is not None
        ):
            started.append(path)
            if remaining_avail is not None:
                remaining_avail -= cur_size
    return started


def _should_mmap_pooled(
    pooled_path: pathlib.Path,
    *,
    already_in_ram: bool = False,
    force_mmap: bool = False,
) -> bool:
    """Use read-only ``mmap`` when keeping ``.pooled.npy`` leaves too little RAM."""
    override = os.environ.get(POOLED_MMAP_ENV_VAR)
    if override is not None:
        low = override.strip().lower()
        if low:
            if low in _ENABLE_ENV_VALUES:
                return True
            if low in _DISABLE_ENV_VALUES or low == "never":
                return False
            warnings.warn(
                f"Ignoring unrecognized {POOLED_MMAP_ENV_VAR}={override!r}; "
                "falling back to RAM headroom heuristic.",
                UserWarning,
                stacklevel=2,
            )
    if force_mmap:
        return True
    try:
        size_bytes = int(pooled_path.stat().st_size)
    except OSError:
        return False
    headroom = _pooled_ram_headroom_bytes()
    avail = _available_ram_bytes()
    if avail is None or avail <= 0:
        return (not already_in_ram) and (size_bytes >= _POOLED_MMAP_MIN_BYTES)
    if already_in_ram:
        return avail < headroom
    return (avail - size_bytes) < headroom


def _default_cache_dir() -> pathlib.Path:
    """Return the default user cache directory for Stage-2 aux artifacts."""
    return disk_cache.resolve_xdg_cache_dir("stepcovnet", "selection_aux_cache", "v1")


def resolve_cache_dir() -> pathlib.Path | None:
    """Resolve and verify the writable disk cache directory, or ``None`` if disabled."""
    raw = os.environ.get(AUX_CACHE_ENV_VAR)
    if raw is not None:
        stripped = raw.strip()
        if stripped.lower() in _DISABLE_ENV_VALUES:
            return None
        cache_dir = (
            pathlib.Path(stripped).expanduser() if stripped else _default_cache_dir()
        )
    else:
        cache_dir = _default_cache_dir()
    try:
        cache_dir.mkdir(parents=True, exist_ok=True)
    except OSError:
        return None
    if not os.access(cache_dir, os.R_OK | os.W_OK | os.X_OK):
        return None
    return cache_dir


def _expected_pooled_dtype(
    dataset_config: config.SelectionDatasetConfig,
) -> np.dtype[Any]:
    return np.dtype(
        np.float16 if dataset_config.audio_cache_dtype == "float16" else np.float32
    )


def _pooled_file_matches(
    pooled_path: pathlib.Path,
    *,
    expected_shape: tuple[int, ...],
    expected_dtype: np.dtype[Any],
) -> bool:
    """Check ``.pooled.npy`` header shape and dtype without reading array bytes."""
    try:
        with pooled_path.open("rb") as handle:
            major, minor = np_format.read_magic(handle)
            if (major, minor) == (1, 0):
                shape, _, dtype = np_format.read_array_header_1_0(handle)
            elif (major, minor) == (2, 0):
                shape, _, dtype = np_format.read_array_header_2_0(handle)
            else:
                arr = np.load(pooled_path, mmap_mode="r", allow_pickle=False)
                shape, dtype = arr.shape, arr.dtype
                del arr
    except (OSError, ValueError, EOFError):
        return False
    return (
        tuple(int(d) for d in shape) == expected_shape
        and np.dtype(dtype) == expected_dtype
    )


def _unlink_stale_pooled(pooled_path: pathlib.Path) -> None:
    resolved = pooled_path.resolve()
    with _ACTIVE_MMAP_LOCK:
        _ACTIVE_POOLED_MMAPS.pop(resolved, None)
    with contextlib.suppress(OSError):
        pooled_path.unlink(missing_ok=True)


def _load_pooled_bundle(
    pooled_path: pathlib.Path,
    charts: Sequence[chart_mod.SelectionChart],
    dataset_config: config.SelectionDatasetConfig,
    *,
    force_mmap: bool = False,
    allow_prewarm: bool = True,
    register_active_mmap: bool = True,
) -> bool:
    """Load and validate ``.pooled.npy``, unlinking stale shape/dtype mismatches."""
    if not pooled_path.is_file():
        return False

    expected_counts = np.asarray([c.n_steps for c in charts], dtype=np.int64)
    total_steps = int(expected_counts.sum())
    expected_dtype = _expected_pooled_dtype(dataset_config)
    r_key = int(dataset_config.audio_radius)

    try:
        size_bytes = int(pooled_path.stat().st_size)
    except OSError:
        size_bytes = 0
    avail_before = _available_ram_bytes()
    headroom_bytes = _pooled_ram_headroom_bytes()
    use_mmap = _should_mmap_pooled(pooled_path, force_mmap=force_mmap)
    try:
        pooled_all = np.load(
            pooled_path,
            mmap_mode="r" if use_mmap else None,
            allow_pickle=False,
        )
    except (OSError, ValueError, EOFError):
        _unlink_stale_pooled(pooled_path)
        return False

    if (
        pooled_all.ndim < 3
        or int(pooled_all.shape[0]) != total_steps
        or int(pooled_all.shape[1]) != 2
        or pooled_all.dtype != expected_dtype
    ):
        mm = getattr(pooled_all, "_mmap", None)
        if mm is not None:
            with contextlib.suppress(OSError, ValueError):
                mm.close()
        del pooled_all
        _unlink_stale_pooled(pooled_path)
        return False

    dropped_page_cache = False
    prewarm_started = False
    resolved_pooled = pooled_path.resolve()
    if not use_mmap:
        with _ACTIVE_MMAP_LOCK:
            _ACTIVE_POOLED_MMAPS.pop(resolved_pooled, None)
        dropped_page_cache = _advise_dontneed(pooled_path)
        if size_bytes >= _POOLED_MMAP_MIN_BYTES:
            _malloc_trim()
    else:
        if register_active_mmap:
            with _ACTIVE_MMAP_LOCK:
                _ACTIVE_POOLED_MMAPS[resolved_pooled] = size_bytes
        if allow_prewarm:
            prewarm_started = (
                _spawn_mmap_page_cache_prewarm(
                    pooled_path,
                    size_bytes=size_bytes,
                    avail_bytes=avail_before,
                )
                is not None
            )
    if size_bytes >= _POOLED_RAM_LOG_MIN_BYTES:
        avail_str = (
            f"{avail_before / float(1024**3):.2f}GiB"
            if avail_before is not None
            else "unknown"
        )
        print(
            f"[selection_aux] pooled load mode={'mmap' if use_mmap else 'ram'} "
            f"size={size_bytes / float(1024**3):.2f}GiB avail={avail_str} "
            f"headroom={headroom_bytes / float(1024**3):.1f}GiB "
            f"fadvise_dontneed={dropped_page_cache}"
            f"{' bg_prewarm=True' if prewarm_started else ''}",
            flush=True,
        )

    offsets = np.zeros(len(charts) + 1, dtype=np.int64)
    np.cumsum(expected_counts, out=offsets[1:])
    for i, chart in enumerate(charts):
        start, end = int(offsets[i]), int(offsets[i + 1])
        slc = pooled_all[start:end]
        if slc.flags.writeable:
            slc.setflags(write=False)
        chart._ddcl_mert_pooled_cache = (r_key, slc)
    return True


def try_load_cached_aux(
    cache_dir: pathlib.Path,
    cache_key: str,
    charts: Sequence[chart_mod.SelectionChart],
    dataset_config: config.SelectionDatasetConfig,
    *,
    motif_k: int,
    need_pooled: bool,
    force_mmap_pooled: bool = False,
    allow_prewarm: bool = True,
    register_active_mmap: bool = True,
) -> tuple[bool, bool]:
    """Attempt to restore precomputed aux/motif and pooled caches from ``cache_dir``."""
    core_path = cache_dir / f"{cache_key}.core.npz"
    core_hit = _core._load_core_bundle(
        core_path,
        cache_key,
        charts,
        dataset_config,
        motif_k=motif_k,
    )
    if core_hit:
        disk_cache.touch_cache_hit(core_path)
    pooled_hit = True
    if need_pooled:
        pooled_path = cache_dir / f"{cache_key}.pooled.npy"
        pooled_hit = _load_pooled_bundle(
            pooled_path,
            charts,
            dataset_config,
            force_mmap=force_mmap_pooled,
            allow_prewarm=allow_prewarm,
            register_active_mmap=register_active_mmap,
        )
        if pooled_hit:
            disk_cache.touch_cache_hit(pooled_path)
    return core_hit, pooled_hit


def save_cached_aux(
    cache_dir: pathlib.Path,
    cache_key: str,
    charts: Sequence[chart_mod.SelectionChart],
    dataset_config: config.SelectionDatasetConfig,
    *,
    motif_k: int,
    need_pooled: bool,
    force_mmap_pooled: bool = False,
    protected_filenames: Sequence[pathlib.Path] = (),
) -> tuple[bool, bool]:
    """Persist computed aux/motif and optional pooled caches atomically to disk."""
    r_key = int(dataset_config.audio_radius)
    step_counts = np.asarray([c.n_steps for c in charts], dtype=np.int64)
    core_path = cache_dir / f"{cache_key}.core.npz"
    all_protected = (
        core_path,
        cache_dir / f"{cache_key}.pooled.npy",
        *protected_filenames,
    )
    max_cache_bytes = disk_cache.resolve_cache_max_bytes(
        AUX_CACHE_MAX_GIB_ENV_VAR, DEFAULT_AUX_CACHE_MAX_GIB
    )
    core_saved = _core._save_core_bundle(
        core_path,
        cache_key,
        charts,
        dataset_config,
        motif_k=motif_k,
        step_counts=step_counts,
    )
    if core_saved:
        disk_cache.record_cache_write(
            cache_dir,
            disk_cache.safe_file_size(core_path),
            suffixes=_AUX_CACHE_SUFFIXES,
        )
    pooled_saved = False
    pooled_path = cache_dir / f"{cache_key}.pooled.npy"
    if need_pooled:
        pooled_parts = [
            c._ddcl_mert_pooled_cache[1]
            for c in charts
            if c._ddcl_mert_pooled_cache is not None
            and c._ddcl_mert_pooled_cache[0] == r_key
        ]
        if len(pooled_parts) == len(charts):
            tail_shapes = {arr.shape[1:] for arr in pooled_parts if arr.shape[0] > 0}
            if len(tail_shapes) == 1:
                tail_shape = next(iter(tail_shapes))
                total_rows = sum(int(arr.shape[0]) for arr in pooled_parts)
                out_dtype = _expected_pooled_dtype(dataset_config)
                expected_shape = (total_rows, *tail_shape)
                need_write = not pooled_path.is_file()
                stale = not need_write and not _pooled_file_matches(
                    pooled_path,
                    expected_shape=expected_shape,
                    expected_dtype=out_dtype,
                )
                if need_write or stale:
                    pooled_nbytes = (
                        total_rows * int(np.prod(tail_shape)) * out_dtype.itemsize
                    )
                    stale_bytes = disk_cache.safe_file_size(pooled_path) if stale else 0
                    effective_max_bytes = max_cache_bytes + stale_bytes
                    fits_budget = False
                    if pooled_nbytes <= max_cache_bytes:
                        disk_cache.enforce_disk_cache_budget(
                            cache_dir,
                            max_bytes=max(0, effective_max_bytes - pooled_nbytes),
                            suffixes=_AUX_CACHE_SUFFIXES,
                            protected_filenames=all_protected,
                        )
                        try:
                            free_bytes = int(shutil.disk_usage(cache_dir).free)
                        except OSError:
                            free_bytes = 0
                        has_free_floor = free_bytes > MIN_POOLED_CACHE_FREE_BYTES and (
                            free_bytes > (pooled_nbytes + 1024 * 1024 * 1024)
                        )
                        fits_budget = has_free_floor and disk_cache.can_write_to_cache(
                            cache_dir,
                            pooled_nbytes,
                            min_free_bytes=MIN_POOLED_CACHE_FREE_BYTES,
                            max_bytes=effective_max_bytes,
                            suffixes=_AUX_CACHE_SUFFIXES,
                            free_bytes=free_bytes,
                        )
                    if fits_budget:
                        if stale:
                            _unlink_stale_pooled(pooled_path)
                        try:

                            def _stream_pooled(f: Any) -> None:
                                np_format.write_array_header_2_0(
                                    f,
                                    {
                                        "descr": np_format.dtype_to_descr(out_dtype),
                                        "fortran_order": False,
                                        "shape": expected_shape,
                                    },
                                )
                                for arr in pooled_parts:
                                    if arr.shape[0] > 0:
                                        f.write(
                                            np.ascontiguousarray(
                                                arr, dtype=out_dtype
                                            ).tobytes()
                                        )

                            _atomic_write(pooled_path, _stream_pooled)
                            if stale:
                                disk_cache.measure_dir_bytes(
                                    cache_dir, suffixes=_AUX_CACHE_SUFFIXES
                                )
                            else:
                                disk_cache.record_cache_write(
                                    cache_dir,
                                    disk_cache.safe_file_size(pooled_path)
                                    or pooled_nbytes,
                                    suffixes=_AUX_CACHE_SUFFIXES,
                                )
                            pooled_saved = True
                            if _should_mmap_pooled(
                                pooled_path,
                                already_in_ram=True,
                                force_mmap=force_mmap_pooled,
                            ):
                                del pooled_parts
                                if _load_pooled_bundle(
                                    pooled_path,
                                    charts,
                                    dataset_config,
                                    force_mmap=True,
                                    allow_prewarm=False,
                                ):
                                    _malloc_trim()
                            else:
                                _advise_dontneed(pooled_path)
                                _malloc_trim()
                        except OSError:
                            pooled_saved = False
                            if stale:
                                disk_cache.measure_dir_bytes(
                                    cache_dir, suffixes=_AUX_CACHE_SUFFIXES
                                )
    if core_saved and not pooled_saved:
        disk_cache.enforce_disk_cache_budget(
            cache_dir,
            max_bytes=max_cache_bytes,
            suffixes=_AUX_CACHE_SUFFIXES,
            protected_filenames=all_protected,
        )

    return core_saved, pooled_saved


__all__ = [
    "AUX_CACHE_ENV_VAR",
    "AUX_CACHE_MAX_GIB_ENV_VAR",
    "DEFAULT_AUX_CACHE_MAX_GIB",
    "MIN_POOLED_CACHE_FREE_BYTES",
    "POOLED_MMAP_ENV_VAR",
    "POOLED_MMAP_POST_EP1_REWARM_HEADROOM_BYTES",
    "POOLED_MMAP_PREWARM_ENV_VAR",
    "POOLED_RAM_HEADROOM_GIB_ENV_VAR",
    "build_cache_key",
    "resolve_cache_dir",
    "rewarm_active_pooled_mmap_if_needed",
    "save_cached_aux",
    "try_load_cached_aux",
]
