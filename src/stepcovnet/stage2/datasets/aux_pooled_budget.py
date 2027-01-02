"""Shared disk-budget, RAM-headroom, and header helpers for Stage-2 ``.pooled.npy`` caches."""

from __future__ import annotations

import contextlib
import ctypes
import gc
import math
import os
import pathlib
import shutil
import warnings
from collections.abc import Iterable
from typing import Any

import numpy as np
from numpy.lib import format as np_format

from stepcovnet.core import disk_cache
from stepcovnet.stage2 import config

POOLED_RAM_HEADROOM_GIB_ENV_VAR = "STEPCOVNET_POOLED_RAM_HEADROOM_GIB"
DEFAULT_DUAL_SSL_AUX_CACHE_MAX_GIB = 2.0 * disk_cache.DEFAULT_AUX_CACHE_MAX_GIB
_POOLED_RAM_HEADROOM_BYTES = 16 * 1024 * 1024 * 1024
_GIB_FLOAT = float(1024**3)
_FREE_SPACE_SAFETY_BYTES = 1024 * 1024 * 1024


def resolve_pooled_cache_max_bytes(
    dataset_config: config.SelectionDatasetConfig | None = None,
    *,
    is_dual_ssl: bool | None = None,
    env_var: str = disk_cache.AUX_CACHE_MAX_GIB_ENV_VAR,
    default_gib: float = disk_cache.DEFAULT_AUX_CACHE_MAX_GIB,
) -> int:
    """Resolve disk-cache budget in bytes, scaling default cap 2x for Dual-SSL.

    Honors any explicit ``STEPCOVNET_AUX_CACHE_MAX_GIB`` override verbatim; when
    unset, Dual-SSL runs (``is_dual_ssl=True`` or ``secondary_mert_file_suffix``
    set, 2x feature width) use ``float(default_gib) * 2.0`` so ~53 GiB
    ``.pooled.npy`` caches and their q8 sidecars stream to disk instead of
    falling back to host RAM or fp16 mmap.

    Args:
        dataset_config: Optional dataset config indicating Dual-SSL mode.
        is_dual_ssl: Optional explicit Dual-SSL flag when ``dataset_config`` is
            unavailable (overrides ``dataset_config`` when provided).
        env_var: Environment variable name overriding the default GiB cap.
        default_gib: Single-SSL default cap in GiB.

    Returns:
        Positive cache budget in bytes.
    """
    if is_dual_ssl is not None:
        is_dual = bool(is_dual_ssl)
    elif dataset_config is not None:
        is_dual = bool(str(dataset_config.secondary_mert_file_suffix or "").strip())
    else:
        is_dual = False
    eff_default = float(default_gib) * 2.0 if is_dual else float(default_gib)
    return disk_cache.resolve_cache_max_bytes(env_var, eff_default)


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
                return int(gib * _GIB_FLOAT)
            warnings.warn(
                f"Ignoring invalid {POOLED_RAM_HEADROOM_GIB_ENV_VAR}={raw!r}; "
                f"using default {_POOLED_RAM_HEADROOM_BYTES / _GIB_FLOAT:.1f} GiB.",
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


def check_pooled_write_budget(
    cache_dir: pathlib.Path,
    *,
    pooled_nbytes: int,
    stale_bytes: int,
    max_cache_bytes: int,
    min_free_bytes: int,
    suffixes: tuple[str, ...],
    protected_filenames: Iterable[pathlib.Path],
    action: str,
    fallback: str,
    remedy: str,
    max_gib_env_var: str = disk_cache.AUX_CACHE_MAX_GIB_ENV_VAR,
) -> bool:
    """Enforce aux cache budget for writing ``.pooled.npy``, warning on refusal.

    Never evicts existing cache files when ``pooled_nbytes > max_cache_bytes``,
    and never refuses silently so budget-induced RAM fallbacks are always loud.

    Args:
        cache_dir: Target aux cache directory.
        pooled_nbytes: Incoming uncompressed ``.pooled.npy`` size in bytes.
        stale_bytes: Size of an existing stale target file being replaced.
        max_cache_bytes: Configured aux cache cap in bytes.
        min_free_bytes: Minimum filesystem free-space floor in bytes.
        suffixes: Allowed filename suffixes managed by this cache.
        protected_filenames: Paths excluded from LRU eviction.
        action: Short verb phrase describing the write attempt.
        fallback: Phrase describing what happened instead (e.g. ``"fell back to RAM"``).
        remedy: Phrase explaining why raising ``max_gib_env_var`` helps.
        max_gib_env_var: Environment variable name controlling ``max_cache_bytes``.

    Returns:
        ``True`` if the write fits within budget and free-space guards.
    """
    if pooled_nbytes > max_cache_bytes:
        warnings.warn(
            f"{action} ({pooled_nbytes / _GIB_FLOAT:.2f} GiB) {fallback} because it "
            f"exceeds {max_gib_env_var} ({max_cache_bytes / _GIB_FLOAT:.2f} GiB); "
            f"raise {max_gib_env_var} to {remedy}.",
            UserWarning,
            stacklevel=3,
        )
        return False

    effective_max_bytes = max_cache_bytes + stale_bytes
    disk_cache.enforce_disk_cache_budget(
        cache_dir,
        max_bytes=max(0, effective_max_bytes - pooled_nbytes),
        suffixes=suffixes,
        protected_filenames=protected_filenames,
    )
    try:
        free_bytes = int(shutil.disk_usage(cache_dir).free)
    except OSError:
        free_bytes = 0
    has_free_floor = free_bytes > min_free_bytes and (
        free_bytes > (pooled_nbytes + _FREE_SPACE_SAFETY_BYTES)
    )
    fits_budget = has_free_floor and disk_cache.can_write_to_cache(
        cache_dir,
        pooled_nbytes,
        min_free_bytes=min_free_bytes,
        max_bytes=effective_max_bytes,
        suffixes=suffixes,
        free_bytes=free_bytes,
    )
    if not fits_budget:
        warnings.warn(
            f"{action} ({pooled_nbytes / _GIB_FLOAT:.2f} GiB) {fallback} due to "
            f"insufficient disk space or cache budget "
            f"(free={free_bytes / _GIB_FLOAT:.2f} GiB, "
            f"{max_gib_env_var}={max_cache_bytes / _GIB_FLOAT:.2f} GiB); "
            f"free disk space or raise {max_gib_env_var} to {remedy}.",
            UserWarning,
            stacklevel=3,
        )
    return fits_budget


def _default_cache_dir() -> pathlib.Path:
    """Return the default user cache directory for Stage-2 aux artifacts."""
    return disk_cache.resolve_xdg_cache_dir("stepcovnet", "selection_aux_cache", "v1")


def _resolve_cache_dir(
    env_var: str,
    disable_values: frozenset[str],
) -> pathlib.Path | None:
    """Resolve and verify a writable disk cache directory, or ``None`` if disabled."""
    raw = os.environ.get(env_var)
    if raw is not None:
        stripped = raw.strip()
        if stripped.lower() in disable_values:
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


def _stream_pooled_to_disk(
    pooled_path: pathlib.Path,
    pooled_parts: list[np.ndarray],
    out_dtype: np.dtype[Any],
    expected_shape: tuple[int, ...],
    atomic_write: Any,
) -> None:
    """Atomically stream ``pooled_parts`` into a v2.0 ``.npy`` file."""

    def _writer(f: Any) -> None:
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
                f.write(np.ascontiguousarray(arr, dtype=out_dtype).tobytes())

    atomic_write(pooled_path, _writer)


__all__ = [
    "DEFAULT_DUAL_SSL_AUX_CACHE_MAX_GIB",
    "POOLED_RAM_HEADROOM_GIB_ENV_VAR",
    "_POOLED_RAM_HEADROOM_BYTES",
    "_advise_dontneed",
    "_available_ram_bytes",
    "_default_cache_dir",
    "_expected_pooled_dtype",
    "_malloc_trim",
    "_pooled_file_matches",
    "_pooled_ram_headroom_bytes",
    "_resolve_cache_dir",
    "_stream_pooled_to_disk",
    "check_pooled_write_budget",
    "resolve_pooled_cache_max_bytes",
]
