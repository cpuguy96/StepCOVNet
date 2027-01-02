"""Low-RAM streaming disk writer for Stage-2 ``.pooled.npy`` aux caches."""

from __future__ import annotations

import contextlib
import math
import os
import pathlib
import tempfile
import threading
import warnings
from collections.abc import Callable, Sequence

import numpy as np

from stepcovnet.core import disk_cache
from stepcovnet.stage2 import config
from stepcovnet.stage2.datasets import aux_disk_cache, aux_pooled_io, aux_pooled_q8
from stepcovnet.stage2.datasets import aux_pooled_budget as _budget
from stepcovnet.stage2.datasets import chart as chart_mod

STREAM_FLUSH_INTERVAL_BYTES = 512 * 1024 * 1024
shutil = _budget.shutil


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
        self._row_bytes = 0
        self._fd: int | None = None
        self._data_offset = 0
        self._tmp_path: pathlib.Path | None = None
        self._pooled_path = cache_dir / f"{cache_key}.pooled.npy"
        self._core_path = cache_dir / f"{cache_key}.core.npz"
        self._pooled_nbytes = 0
        self._stale = False
        self._written_indices: set[int] = set()
        self._shape_mismatch = False
        self._dirty_ranges: list[tuple[int, int]] = []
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
        """Return True when slices are actively streaming into a disk file."""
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
                or self._fd is None
                or self._tail_shape is None
                or chart_idx not in self._written_indices
            ):
                return None
            start = int(self._offsets[chart_idx])
            end = int(self._offsets[chart_idx + 1])
            out = np.empty((end - start, *self._tail_shape), dtype=self._out_dtype)
            nbytes = int(out.nbytes)
            if nbytes > 0:
                aux_pooled_io.pread_into_all(
                    self._fd,
                    aux_pooled_io.raw_bytes_view(out),
                    self._data_offset + start * self._row_bytes,
                    nbytes,
                )
            return out

    def _close_fd(self, *, sync: bool = False) -> None:
        if self._fd is not None:
            fd = self._fd
            self._fd = None
            if sync:
                with contextlib.suppress(OSError):
                    aux_pooled_io.sync_fd(fd)
                aux_pooled_io.advise_dontneed_range(fd, 0, 0, full_file=True)
            with contextlib.suppress(OSError):
                os.close(fd)

    def close(self) -> None:
        """Release any open file descriptor and remove uncommitted temp files."""
        with self._lock:
            self._close_fd(sync=False)
            self._dirty_ranges.clear()
            self._bytes_since_flush = 0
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
        max_cache_bytes = _budget.resolve_pooled_cache_max_bytes(
            self.dataset_config,
            env_var=aux_disk_cache.AUX_CACHE_MAX_GIB_ENV_VAR,
            default_gib=aux_disk_cache.DEFAULT_AUX_CACHE_MAX_GIB,
        )
        stale = self._pooled_path.is_file() and not aux_disk_cache._pooled_file_matches(
            self._pooled_path,
            expected_shape=expected_shape,
            expected_dtype=self._out_dtype,
        )
        stale_bytes = disk_cache.safe_file_size(self._pooled_path) if stale else 0
        if not _budget.check_pooled_write_budget(
            self.cache_dir,
            pooled_nbytes=pooled_nbytes,
            stale_bytes=stale_bytes,
            max_cache_bytes=max_cache_bytes,
            min_free_bytes=aux_disk_cache.MIN_POOLED_CACHE_FREE_BYTES,
            suffixes=aux_disk_cache._AUX_CACHE_SUFFIXES,
            protected_filenames=(
                self._core_path,
                self._pooled_path,
                *self._protected_filenames,
            ),
            action="Streaming .pooled.npy",
            fallback="fell back to RAM",
            remedy="stream to disk and avoid host OOM",
            max_gib_env_var=aux_disk_cache.AUX_CACHE_MAX_GIB_ENV_VAR,
        ):
            self._mode = "ram"
            return

        tmp_path: pathlib.Path | None = None
        fd: int | None = None
        try:
            with tempfile.NamedTemporaryFile(
                mode="wb",
                dir=self.cache_dir,
                prefix=f".{self._pooled_path.name}.",
                suffix=".tmp",
                delete=False,
            ) as handle:
                tmp_path = pathlib.Path(handle.name)
            flags = os.O_RDWR | os.O_CREAT | getattr(os, "O_BINARY", 0)
            fd = os.open(str(tmp_path), flags, 0o600)
            data_offset = aux_pooled_io.write_npy_header(
                fd, expected_shape, self._out_dtype
            )
            os.ftruncate(fd, data_offset + pooled_nbytes)
        except OSError:
            if fd is not None:
                with contextlib.suppress(OSError):
                    os.close(fd)
            if tmp_path is not None:
                with contextlib.suppress(OSError):
                    tmp_path.unlink(missing_ok=True)
            self._mode = "ram"
            return

        self._tail_shape = tail_shape
        self._row_bytes = int(math.prod(tail_shape)) * self._out_dtype.itemsize
        self._pooled_nbytes = pooled_nbytes
        self._stale = stale
        self._tmp_path = tmp_path
        self._fd = fd
        self._data_offset = data_offset
        self._mode = "stream"
        self._entered_stream = True

    def _record_written_range(self, byte_offset: int, written_bytes: int) -> None:
        flush_ranges: list[tuple[int, int]] | None = None
        fd: int | None = None
        with self._lock:
            if written_bytes > 0:
                self._dirty_ranges.append((byte_offset, written_bytes))
                self._bytes_since_flush += written_bytes
            if self._bytes_since_flush >= self._flush_interval_bytes:
                flush_ranges = self._dirty_ranges
                self._dirty_ranges = []
                self._bytes_since_flush = 0
                fd = self._fd
        if flush_ranges and fd is not None:
            aux_pooled_io.flush_and_drop_ranges(fd, flush_ranges)

    def _write_rows(self, start_row: int, arr: np.ndarray) -> tuple[int, int]:
        assert self._fd is not None
        src_arr = (
            arr
            if (arr.dtype == self._out_dtype and arr.flags.c_contiguous)
            else np.ascontiguousarray(arr, dtype=self._out_dtype)
        )
        byte_offset = self._data_offset + start_row * self._row_bytes
        mv = aux_pooled_io.raw_bytes_view(src_arr)
        aux_pooled_io.pwrite_all(self._fd, mv, byte_offset, lock=self._lock)
        return (byte_offset, len(mv))

    def copy_from_pooled_npy(
        self,
        src_path: pathlib.Path,
        chart_pairs: Sequence[tuple[int, int]],
        src_offsets: np.ndarray,
        *,
        on_chart_slice: Callable[[int, np.ndarray], None] | None = None,
    ) -> bool:
        """Bulk-copy contiguous chart slices from ``src_path`` via bounded chunks.

        Initializes disk-streaming mode from ``src_path`` header when ``_mode``
        is unset. Returns ``False`` (making zero writes) when streaming is
        inactive or ``src_path`` dtype, order, or shape is incompatible so the
        caller can fall back to slice-wise ``write_chart``.
        """
        if not chart_pairs:
            return False
        layout = aux_pooled_io.read_npy_data_layout(src_path)
        if layout is None:
            return False
        shape, src_dtype, src_data_offset, fortran_order = layout
        if (
            fortran_order
            or len(shape) < 3
            or src_dtype != self._out_dtype
            or shape[0] != int(src_offsets[-1])
        ):
            return False
        tail_shape = tuple(int(d) for d in shape[1:])
        if self._mode is None:
            with self._lock:
                if self._mode is None:
                    self._init_mode_locked(tail_shape)
        if (
            self._mode != "stream"
            or self._fd is None
            or self._fd < 0
            or self._tail_shape != tail_shape
        ):
            return False

        valid_items: list[tuple[int, int, int, int]] = []
        zero_targets: list[int] = []
        n_src = len(src_offsets) - 1
        n_dst = len(self.charts)
        for s_idx, t_idx in chart_pairs:
            if not (0 <= s_idx < n_src and 0 <= t_idx < n_dst):
                with self._lock:
                    self._shape_mismatch = True
                continue
            s0, s1 = int(src_offsets[s_idx]), int(src_offsets[s_idx + 1])
            t0, t1 = int(self._offsets[t_idx]), int(self._offsets[t_idx + 1])
            if (s1 - s0) != (t1 - t0):
                with self._lock:
                    self._shape_mismatch = True
                continue
            if s1 == s0:
                zero_targets.append(t_idx)
            else:
                valid_items.append((s0, t0, s1 - s0, t_idx))

        runs = aux_pooled_io.coalesce_contiguous_runs(valid_items)
        src_fd: int | None = None
        if runs:
            flags = os.O_RDONLY | getattr(os, "O_BINARY", 0)
            try:
                src_fd = os.open(str(src_path), flags)
            except OSError:
                return False

        if zero_targets:
            with self._lock:
                self._written_indices.update(zero_targets)
            if on_chart_slice is not None:
                empty_arr = np.empty((0, *tail_shape), dtype=self._out_dtype)
                for t_idx in zero_targets:
                    on_chart_slice(t_idx, empty_arr)

        if not runs:
            return True
        assert src_fd is not None

        try:
            aux_pooled_io.advise_sequential(src_fd)
            max_run_bytes = max(r.row_count for r in runs) * self._row_bytes
            lazy_buf_size = max(
                self._row_bytes,
                min(max_run_bytes, aux_pooled_io.BULK_COPY_CHUNK_BYTES),
            )
            buf_state: list[memoryview] = []
            allow_cfr = on_chart_slice is None

            def _mark_chart(t_idx: int) -> None:
                with self._lock:
                    self._written_indices.add(t_idx)

            for run in runs:
                allow_cfr = aux_pooled_io.stream_run_copy(
                    src_fd,
                    self._fd,
                    run,
                    src_data_offset=src_data_offset,
                    dst_data_offset=self._data_offset,
                    row_bytes=self._row_bytes,
                    tail_shape=tail_shape,
                    out_dtype=self._out_dtype,
                    buf_mv=None,
                    dst_lock=self._lock,
                    allow_cfr=allow_cfr,
                    on_chart_slice=on_chart_slice,
                    on_chunk_written=self._record_written_range,
                    on_chart_written=_mark_chart,
                    buf_state=buf_state,
                    lazy_buf_size=lazy_buf_size,
                )
        finally:
            aux_pooled_io.advise_dontneed_range(src_fd, 0, 0, full_file=True)
            with contextlib.suppress(OSError):
                os.close(src_fd)
        return True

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

        if self._mode != "stream" or self._fd is None:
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
            byte_offset, written_bytes = self._write_rows(start, pooled)
        else:
            byte_offset, written_bytes = 0, 0

        with self._lock:
            self._written_indices.add(chart_idx)
        self._record_written_range(byte_offset, written_bytes)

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
            or self._fd is None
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
                    self._write_rows(start, arr)
                self._written_indices.add(idx)
            elif expected_rows == 0:
                self._written_indices.add(idx)

        if self._shape_mismatch or len(self._written_indices) != len(self.charts):
            self.close()
            return False

        tmp_path = self._tmp_path
        self._close_fd(sync=True)
        try:
            try:
                tmp_path.replace(self._pooled_path)
            except OSError:
                if not self._stale:
                    raise
                aux_disk_cache._unlink_stale_pooled(self._pooled_path)
                tmp_path.replace(self._pooled_path)
            aux_pooled_q8.unlink_quantized_sidecars(self._pooled_path)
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
