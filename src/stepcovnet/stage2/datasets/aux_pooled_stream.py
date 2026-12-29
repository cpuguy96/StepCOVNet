"""Low-RAM streaming disk writer for Stage-2 ``.pooled.npy`` aux caches."""

from __future__ import annotations

import contextlib
import os
import pathlib
import shutil
import tempfile
import threading
import warnings
from collections.abc import Sequence
from typing import Any

import numpy as np
from numpy.lib import format as np_format

from stepcovnet.core import disk_cache
from stepcovnet.stage2 import config
from stepcovnet.stage2.datasets import aux_disk_cache
from stepcovnet.stage2.datasets import chart as chart_mod

STREAM_FLUSH_INTERVAL_BYTES = 512 * 1024 * 1024


def should_stream_pooled_to_disk(
    *,
    pooled_nbytes: int,
    force_mmap: bool = False,
) -> bool:
    """Return True when cold-miss pooled arrays should stream straight to disk.

    Mirrors :func:`aux_disk_cache._should_mmap_pooled` headroom semantics so
    constrained hosts (e.g. 16 GiB WSL2 or forced-mmap TPU hosts) never
    accumulate multi-GiB pooled arrays in anonymous RAM before writing disk.

    Args:
        pooled_nbytes: Expected uncompressed byte size of ``.pooled.npy``.
        force_mmap: Force disk streaming unless disabled by env override.

    Returns:
        ``True`` if cold-miss warmup should write directly into a disk memmap.
    """
    if pooled_nbytes <= 0:
        return False
    override = os.environ.get(aux_disk_cache.POOLED_MMAP_ENV_VAR)
    if override is not None:
        low = override.strip().lower()
        if low:
            if low in aux_disk_cache._ENABLE_ENV_VALUES:
                return True
            if low in aux_disk_cache._DISABLE_ENV_VALUES or low == "never":
                return False
            warnings.warn(
                f"Ignoring unrecognized {aux_disk_cache.POOLED_MMAP_ENV_VAR}={override!r}; "
                "falling back to RAM headroom heuristic.",
                UserWarning,
                stacklevel=2,
            )
    if force_mmap:
        return True
    headroom = aux_disk_cache._pooled_ram_headroom_bytes()
    avail = aux_disk_cache._available_ram_bytes()
    if avail is None or avail <= 0:
        return pooled_nbytes >= aux_disk_cache._POOLED_MMAP_MIN_BYTES
    return (avail - pooled_nbytes) < headroom


class StreamingPooledWriter:
    """Thread-safe O(1)-RAM streaming ``.pooled.npy`` writer for cache misses.

    Attributes:
        cache_dir: Target aux cache directory.
        cache_key: Deterministic SHA-256 cache key for this chart collection.
        charts: Sequence of charts whose pooled slices are written in order.
        dataset_config: Dataset config providing ``audio_radius`` and dtype.
        force_mmap_pooled: Whether forced-mmap mode is active (e.g. TPU hosts).
    """

    def __init__(
        self,
        cache_dir: pathlib.Path,
        cache_key: str,
        charts: Sequence[chart_mod.SelectionChart],
        dataset_config: config.SelectionDatasetConfig,
        *,
        force_mmap_pooled: bool = False,
        flush_interval_bytes: int | None = None,
        protected_filenames: Sequence[pathlib.Path] = (),
    ) -> None:
        self.cache_dir = cache_dir
        self.cache_key = cache_key
        self.charts = charts
        self.dataset_config = dataset_config
        self.force_mmap_pooled = bool(force_mmap_pooled)
        self._protected_filenames = tuple(protected_filenames)
        self._flush_interval_bytes = (
            STREAM_FLUSH_INTERVAL_BYTES
            if flush_interval_bytes is None
            else int(flush_interval_bytes)
        )
        self._r_key = int(dataset_config.audio_radius)
        self._out_dtype = aux_disk_cache._expected_pooled_dtype(dataset_config)
        self._counts = np.asarray([c.n_steps for c in charts], dtype=np.int64)
        self._total_steps = int(self._counts.sum())
        self._offsets = np.zeros(len(charts) + 1, dtype=np.int64)
        np.cumsum(self._counts, out=self._offsets[1:])
        self._lock = threading.Lock()
        self._mode: str | None = None
        self._tail_shape: tuple[int, ...] | None = None
        self._mm: np.memmap[Any, Any] | None = None
        self._tmp_path: pathlib.Path | None = None
        self._pooled_path = cache_dir / f"{cache_key}.pooled.npy"
        self._core_path = cache_dir / f"{cache_key}.core.npz"
        self._pooled_nbytes = 0
        self._stale = False
        self._written_indices: set[int] = set()
        self._shape_mismatch = False
        self._bytes_since_flush = 0
        self._entered_stream = False
        self._committed = False
        self._finalized = False

    def __enter__(self) -> StreamingPooledWriter:
        return self

    def __exit__(self, *_exc: object) -> None:
        self.close()

    @property
    def is_streaming(self) -> bool:
        """Return True when slices are actively streaming into a disk memmap."""
        return self._mode == "stream"

    @property
    def entered_stream(self) -> bool:
        """Return True if this writer ever entered disk-streaming mode."""
        return self._entered_stream

    @property
    def committed(self) -> bool:
        """Return True once ``.pooled.npy`` was atomically committed on disk."""
        return self._committed

    def has_chart(self, chart_idx: int) -> bool:
        """Return True if ``charts[chart_idx]`` was already written to this stream."""
        with self._lock:
            return chart_idx in self._written_indices

    def read_chart(self, chart_idx: int) -> np.ndarray | None:
        """Return a copied pooled slice for ``chart_idx`` when streamed, else ``None``."""
        with self._lock:
            if (
                self._mode != "stream"
                or self._mm is None
                or chart_idx not in self._written_indices
            ):
                return None
            start = int(self._offsets[chart_idx])
            end = int(self._offsets[chart_idx + 1])
            return np.array(self._mm[start:end], copy=True)

    def _close_memmap(self) -> None:
        if self._mm is not None:
            with contextlib.suppress(OSError, ValueError):
                self._mm.flush()
            mm_obj = getattr(self._mm, "_mmap", None)
            if mm_obj is not None:
                with contextlib.suppress(OSError, ValueError):
                    mm_obj.close()
            self._mm = None

    def close(self) -> None:
        """Release any open memmap handle and remove uncommitted temp files."""
        with self._lock:
            self._close_memmap()
            if self._tmp_path is not None:
                with contextlib.suppress(OSError):
                    self._tmp_path.unlink(missing_ok=True)
                self._tmp_path = None
            self._mode = "closed"

    def _init_mode_locked(self, tail_shape: tuple[int, ...]) -> None:
        if self._mode is not None:
            return
        # _load_pooled_bundle requires ndim >= 3, i.e. len(tail_shape) >= 2.
        if self._total_steps <= 0 or len(tail_shape) < 2:
            self._mode = "ram"
            return
        pooled_nbytes = (
            self._total_steps * int(np.prod(tail_shape)) * self._out_dtype.itemsize
        )
        if not should_stream_pooled_to_disk(
            pooled_nbytes=pooled_nbytes,
            force_mmap=self.force_mmap_pooled,
        ):
            self._mode = "ram"
            return

        expected_shape = (self._total_steps, *tail_shape)
        max_cache_bytes = disk_cache.resolve_cache_max_bytes(
            aux_disk_cache.AUX_CACHE_MAX_GIB_ENV_VAR,
            aux_disk_cache.DEFAULT_AUX_CACHE_MAX_GIB,
        )
        stale = self._pooled_path.is_file() and not aux_disk_cache._pooled_file_matches(
            self._pooled_path,
            expected_shape=expected_shape,
            expected_dtype=self._out_dtype,
        )
        stale_bytes = disk_cache.safe_file_size(self._pooled_path) if stale else 0
        effective_max_bytes = max_cache_bytes + stale_bytes
        if pooled_nbytes > max_cache_bytes:
            self._mode = "ram"
            return
        disk_cache.enforce_disk_cache_budget(
            self.cache_dir,
            max_bytes=max(0, effective_max_bytes - pooled_nbytes),
            suffixes=aux_disk_cache._AUX_CACHE_SUFFIXES,
            protected_filenames=(
                self._core_path,
                self._pooled_path,
                *self._protected_filenames,
            ),
        )
        try:
            free_bytes = int(shutil.disk_usage(self.cache_dir).free)
        except OSError:
            free_bytes = 0
        has_free_floor = free_bytes > aux_disk_cache.MIN_POOLED_CACHE_FREE_BYTES and (
            free_bytes > (pooled_nbytes + 1024 * 1024 * 1024)
        )
        fits_budget = has_free_floor and disk_cache.can_write_to_cache(
            self.cache_dir,
            pooled_nbytes,
            min_free_bytes=aux_disk_cache.MIN_POOLED_CACHE_FREE_BYTES,
            max_bytes=effective_max_bytes,
            suffixes=aux_disk_cache._AUX_CACHE_SUFFIXES,
            free_bytes=free_bytes,
        )
        if not fits_budget:
            self._mode = "ram"
            return

        tmp_path: pathlib.Path | None = None
        try:
            with tempfile.NamedTemporaryFile(
                mode="wb",
                dir=self.cache_dir,
                prefix=f".{self._pooled_path.name}.",
                suffix=".tmp",
                delete=False,
            ) as handle:
                tmp_path = pathlib.Path(handle.name)
            mm = np_format.open_memmap(
                tmp_path,
                mode="w+",
                dtype=self._out_dtype,
                shape=expected_shape,
            )
        except OSError:
            if tmp_path is not None:
                with contextlib.suppress(OSError):
                    tmp_path.unlink(missing_ok=True)
            self._mode = "ram"
            return

        self._tail_shape = tail_shape
        self._pooled_nbytes = pooled_nbytes
        self._stale = stale
        self._tmp_path = tmp_path
        self._mm = mm
        self._mode = "stream"
        self._entered_stream = True

    def write_chart(self, chart_idx: int, pooled: np.ndarray) -> None:
        """Record ``pooled`` for ``charts[chart_idx]`` via disk stream or RAM.

        Args:
            chart_idx: Index into ``self.charts``.
            pooled: Per-step pooled audio array of shape ``(n_steps, 2, *D)``.
        """
        chart = self.charts[chart_idx]
        n_rows = int(pooled.shape[0])
        if n_rows == 0 and self._mode is None:
            ram_arr = (
                np.array(pooled, copy=True) if isinstance(pooled, np.memmap) else pooled
            )
            ram_arr.setflags(write=False)
            chart._ddcl_mert_pooled_cache = (self._r_key, ram_arr)
            return
        if self._mode is None:
            with self._lock:
                if self._mode is None:
                    self._init_mode_locked(tuple(int(d) for d in pooled.shape[1:]))

        if self._mode != "stream" or self._mm is None:
            # Never retain a caller's transient memmap view in RAM cache (closing
            # the source mmap would SIGSEGV on subsequent reads).
            ram_arr = (
                np.array(pooled, copy=True) if isinstance(pooled, np.memmap) else pooled
            )
            ram_arr.setflags(write=False)
            chart._ddcl_mert_pooled_cache = (self._r_key, ram_arr)
            return

        start = int(self._offsets[chart_idx])
        end = int(self._offsets[chart_idx + 1])
        expected_rows = end - start
        if n_rows != expected_rows:
            with self._lock:
                self._shape_mismatch = True
            return

        if n_rows > 0:
            if tuple(int(d) for d in pooled.shape[1:]) != self._tail_shape:
                with self._lock:
                    self._shape_mismatch = True
                return
            self._mm[start:end] = np.ascontiguousarray(pooled, dtype=self._out_dtype)
            written_bytes = (
                expected_rows
                * int(np.prod(self._tail_shape) if self._tail_shape else 1)
                * self._out_dtype.itemsize
            )
        else:
            written_bytes = 0

        should_flush = False
        with self._lock:
            self._written_indices.add(chart_idx)
            self._bytes_since_flush += written_bytes
            if self._bytes_since_flush >= self._flush_interval_bytes:
                self._bytes_since_flush = 0
                should_flush = True
        if should_flush and self._mm is not None and self._tmp_path is not None:
            with contextlib.suppress(OSError, ValueError):
                self._mm.flush()
            aux_disk_cache._advise_dontneed(self._tmp_path)

    def finalize(self) -> bool:
        """Atomically commit the streamed ``.pooled.npy`` and attach read-only mmaps.

        Returns:
            ``True`` when the streamed file was committed and mmap-attached;
            ``False`` when RAM fallback was used or streaming could not commit.
        """
        if self._finalized:
            return False
        self._finalized = True
        if (
            self._mode != "stream"
            or self._mm is None
            or self._tmp_path is None
            or self._tail_shape is None
        ):
            self.close()
            return False

        for idx, chart in enumerate(self.charts):
            if idx in self._written_indices:
                continue
            start = int(self._offsets[idx])
            end = int(self._offsets[idx + 1])
            expected_rows = end - start
            cached = chart._ddcl_mert_pooled_cache
            if cached is not None and cached[0] == self._r_key:
                arr = cached[1]
                if int(arr.shape[0]) != expected_rows:
                    self._shape_mismatch = True
                    break
                if expected_rows > 0:
                    if tuple(int(d) for d in arr.shape[1:]) != self._tail_shape:
                        self._shape_mismatch = True
                        break
                    self._mm[start:end] = np.ascontiguousarray(
                        arr, dtype=self._out_dtype
                    )
                self._written_indices.add(idx)
            elif expected_rows == 0:
                self._written_indices.add(idx)

        if self._shape_mismatch or len(self._written_indices) != len(self.charts):
            self.close()
            return False

        tmp_path = self._tmp_path
        self._close_memmap()
        try:
            try:
                tmp_path.replace(self._pooled_path)
            except OSError:
                if not self._stale:
                    raise
                aux_disk_cache._unlink_stale_pooled(self._pooled_path)
                tmp_path.replace(self._pooled_path)
            self._tmp_path = None
            self._committed = True
            with self._lock:
                self._mode = "closed"
        except OSError:
            self.close()
            if self._stale:
                disk_cache.measure_dir_bytes(
                    self.cache_dir, suffixes=aux_disk_cache._AUX_CACHE_SUFFIXES
                )
            return False

        if self._stale:
            disk_cache.measure_dir_bytes(
                self.cache_dir, suffixes=aux_disk_cache._AUX_CACHE_SUFFIXES
            )
        else:
            disk_cache.record_cache_write(
                self.cache_dir,
                disk_cache.safe_file_size(self._pooled_path) or self._pooled_nbytes,
                suffixes=aux_disk_cache._AUX_CACHE_SUFFIXES,
            )

        loaded = aux_disk_cache._load_pooled_bundle(
            self._pooled_path,
            self.charts,
            self.dataset_config,
            force_mmap=True,
            allow_prewarm=False,
        )
        if not loaded:
            self._committed = self._pooled_path.is_file()
            disk_cache.measure_dir_bytes(
                self.cache_dir, suffixes=aux_disk_cache._AUX_CACHE_SUFFIXES
            )
        aux_disk_cache._malloc_trim()
        return loaded


__all__ = [
    "StreamingPooledWriter",
    "should_stream_pooled_to_disk",
]
