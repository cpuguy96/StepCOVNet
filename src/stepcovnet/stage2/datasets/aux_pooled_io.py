"""Cross-platform raw ``.npy`` fd I/O and bulk contiguous-run copy helpers."""

from __future__ import annotations

import contextlib
import dataclasses
import errno
import io
import math
import os
import pathlib
import threading
from collections.abc import Callable, Sequence
from typing import Any

import numpy as np
from numpy.lib import format as np_format

BULK_COPY_CHUNK_BYTES = 64 * 1024 * 1024
_COPY_FILE_RANGE_FALLBACK_ERRNOS = frozenset(
    {
        errno.EXDEV,
        errno.EINVAL,
        errno.EOPNOTSUPP,
        errno.ENOSYS,
        errno.EBADF,
        errno.EPERM,
    }
)


def _page_size() -> int:
    try:
        ps = int(os.sysconf("SC_PAGE_SIZE"))
        if ps > 0:
            return ps
    except (AttributeError, OSError, ValueError):
        pass
    return 4096


_PAGE_SIZE = _page_size()


@dataclasses.dataclass(slots=True)
class ContiguousRun:
    """Maximal contiguous slice run shared between source and target ``.npy`` files."""

    src_row_start: int
    dst_row_start: int
    row_count: int
    charts: list[tuple[int, int, int]]  # (target_chart_idx, rel_row_start, n_rows)


def raw_bytes_view(arr: np.ndarray) -> memoryview:
    """Return a zero-copy 1D byte ``memoryview`` for a C-contiguous NumPy array."""
    if arr.size == 0:
        return memoryview(b"")
    return memoryview(arr.ravel().view(np.uint8))


def read_npy_data_layout(
    path: pathlib.Path,
) -> tuple[tuple[int, ...], np.dtype[Any], int, bool] | None:
    """Read ``(shape, dtype, data_offset, fortran_order)`` from a ``.npy`` header.

    Returns ``None`` on unsupported versions, object dtypes, corrupt headers, or
    truncated payloads.
    """
    try:
        with path.open("rb") as handle:
            major, minor = np_format.read_magic(handle)
            if (major, minor) == (1, 0):
                shape, fortran_order, dtype = np_format.read_array_header_1_0(handle)
            elif (major, minor) == (2, 0):
                shape, fortran_order, dtype = np_format.read_array_header_2_0(handle)
            else:
                return None
            shape_t = tuple(int(d) for d in shape)
            dtype_o = np.dtype(dtype)
            if dtype_o.hasobject or any(d < 0 for d in shape_t):
                return None
            data_offset = int(handle.tell())
            expected_end = data_offset + math.prod(shape_t) * int(dtype_o.itemsize)
            if int(os.fstat(handle.fileno()).st_size) < expected_end:
                return None
    except (OSError, ValueError, EOFError):
        return None
    return (shape_t, dtype_o, data_offset, bool(fortran_order))


def pwrite_all(
    fd: int,
    data: bytes | bytearray | memoryview,
    offset: int,
    lock: threading.Lock | None = None,
) -> None:
    """Write every byte of ``data`` at ``offset`` handling short writes."""
    mv = data if isinstance(data, memoryview) else memoryview(data)
    if mv.format != "B" or mv.ndim != 1:
        mv = mv.cast("B")
    total = len(mv)
    if total == 0:
        return
    pwrite_fn = getattr(os, "pwrite", None)
    written = 0
    if pwrite_fn is not None:
        while written < total:
            n = int(pwrite_fn(fd, mv[written:], offset + written))
            if n <= 0:
                raise OSError(errno.EIO, f"Short pwrite at offset {offset + written}")
            written += n
        return
    # Windows fallback: serialize lseek + write on the shared fd.
    ctx = lock if lock is not None else contextlib.nullcontext()
    with ctx:
        os.lseek(fd, offset, os.SEEK_SET)
        while written < total:
            n = int(os.write(fd, mv[written:]))
            if n <= 0:
                raise OSError(errno.EIO, f"Short write at offset {offset + written}")
            written += n


def pread_into_all(
    fd: int,
    buf_mv: memoryview,
    offset: int,
    nbytes: int,
    lock: threading.Lock | None = None,
) -> None:
    """Read exactly ``nbytes`` from ``fd`` at ``offset`` into ``buf_mv[:nbytes]``."""
    if nbytes <= 0:
        return
    if len(buf_mv) < nbytes:
        raise ValueError(f"Buffer too small: len={len(buf_mv)} < nbytes={nbytes}")
    preadv_fn = getattr(os, "preadv", None)
    pos = 0
    if preadv_fn is not None:
        while pos < nbytes:
            n = int(preadv_fn(fd, [buf_mv[pos:nbytes]], offset + pos))
            if n == 0:
                raise EOFError(f"Unexpected EOF reading {nbytes} bytes at {offset}")
            pos += n
        return
    pread_fn = getattr(os, "pread", None)
    if pread_fn is not None:
        while pos < nbytes:
            chunk = pread_fn(fd, nbytes - pos, offset + pos)
            if not chunk:
                raise EOFError(f"Unexpected EOF reading {nbytes} bytes at {offset}")
            end = pos + len(chunk)
            buf_mv[pos:end] = chunk
            pos = end
        return
    ctx = lock if lock is not None else contextlib.nullcontext()
    with ctx:
        os.lseek(fd, offset, os.SEEK_SET)
        while pos < nbytes:
            chunk = os.read(fd, nbytes - pos)
            if not chunk:
                raise EOFError(f"Unexpected EOF reading {nbytes} bytes at {offset}")
            end = pos + len(chunk)
            buf_mv[pos:end] = chunk
            pos = end


def write_npy_header(
    fd: int,
    shape: tuple[int, ...],
    dtype: np.dtype[Any],
    lock: threading.Lock | None = None,
) -> int:
    """Write a v1.0 (or v2.0 for oversized headers) C-order ``.npy`` header at 0."""
    buf = io.BytesIO()
    header: dict[str, Any] = {
        "descr": np_format.dtype_to_descr(np.dtype(dtype)),
        "fortran_order": False,
        "shape": tuple(int(d) for d in shape),
    }
    try:
        np_format.write_array_header_1_0(buf, header)
    except ValueError:
        buf = io.BytesIO()
        np_format.write_array_header_2_0(buf, header)
    raw = buf.getvalue()
    pwrite_all(fd, raw, 0, lock=lock)
    return len(raw)


def sync_fd(fd: int) -> None:
    """Sync file data (``fdatasync`` when available, otherwise ``fsync``)."""
    fdatasync_fn = getattr(os, "fdatasync", None)
    if fdatasync_fn is not None:
        fdatasync_fn(fd)
    else:
        os.fsync(fd)


def advise_sequential(fd: int) -> None:
    """Best-effort ``POSIX_FADV_SEQUENTIAL`` hint on ``fd``."""
    fadvise = getattr(os, "posix_fadvise", None)
    advice = getattr(os, "POSIX_FADV_SEQUENTIAL", None)
    if fadvise is None or advice is None:
        return
    with contextlib.suppress(OSError):
        fadvise(fd, 0, 0, int(advice))


def advise_dontneed_range(
    fd: int,
    offset: int,
    length: int,
    *,
    full_file: bool = False,
) -> None:
    """Evict OS page-cache pages cleanly inside ``[offset, offset + length)``.

    Rounds ``aligned_end`` down for partial chunk drops so the next chunk's
    shared boundary page is never evicted. Pass ``full_file=True`` (or
    ``offset=0, length=0``) to advise the entire file.
    """
    fadvise = getattr(os, "posix_fadvise", None)
    advice = getattr(os, "POSIX_FADV_DONTNEED", None)
    if fadvise is None or advice is None:
        return
    if full_file or (offset == 0 and length == 0):
        with contextlib.suppress(OSError):
            fadvise(fd, 0, 0, int(advice))
        return
    if length <= 0:
        return
    aligned_start = offset & ~(_PAGE_SIZE - 1)
    aligned_end = (offset + length) & ~(_PAGE_SIZE - 1)
    if aligned_end > aligned_start:
        with contextlib.suppress(OSError):
            fadvise(fd, aligned_start, aligned_end - aligned_start, int(advice))


def coalesce_ranges(ranges: Sequence[tuple[int, int]]) -> list[tuple[int, int]]:
    """Sort and merge overlapping/adjacent ``(offset, length)`` byte ranges."""
    valid = sorted((off, ln) for off, ln in ranges if ln > 0)
    if not valid:
        return []
    merged: list[tuple[int, int]] = []
    cur_off, cur_end = valid[0][0], valid[0][0] + valid[0][1]
    for off, ln in valid[1:]:
        end = off + ln
        if off <= cur_end:
            if end > cur_end:
                cur_end = end
        else:
            merged.append((cur_off, cur_end - cur_off))
            cur_off, cur_end = off, end
    merged.append((cur_off, cur_end - cur_off))
    return merged


def flush_and_drop_ranges(fd: int, ranges: Sequence[tuple[int, int]]) -> None:
    """Flush dirty file data and drop page cache only for ``ranges``."""
    merged = coalesce_ranges(ranges)
    if not merged:
        return
    with contextlib.suppress(OSError):
        sync_fd(fd)
    for off, ln in merged:
        advise_dontneed_range(fd, off, ln)


def coalesce_contiguous_runs(
    items: Sequence[tuple[int, int, int, int]],
) -> list[ContiguousRun]:
    """Coalesce ``(src_row_start, dst_row_start, n_rows, target_idx)`` into runs.

    Returns maximal contiguous runs ordered by ``(src_row_start, dst_row_start)``.
    """
    ordered = sorted((s0, t0, n, t_idx) for s0, t0, n, t_idx in items if n > 0)
    runs: list[ContiguousRun] = []
    for s0, t0, n, t_idx in ordered:
        if (
            runs
            and s0 == runs[-1].src_row_start + runs[-1].row_count
            and t0 == runs[-1].dst_row_start + runs[-1].row_count
        ):
            cur = runs[-1]
            cur.charts.append((t_idx, cur.row_count, n))
            cur.row_count += n
        else:
            runs.append(
                ContiguousRun(
                    src_row_start=s0,
                    dst_row_start=t0,
                    row_count=n,
                    charts=[(t_idx, 0, n)],
                )
            )
    return runs


def try_copy_file_range_chunk(
    src_fd: int,
    dst_fd: int,
    src_off: int,
    dst_off: int,
    nbytes: int,
) -> bool:
    """Copy ``nbytes`` in-kernel via ``os.copy_file_range`` when supported.

    Returns ``False`` if ``copy_file_range`` is unavailable or unsupported for
    this filesystem pair; caller should fall back to ``pread`` + ``pwrite``.
    """
    cfr = getattr(os, "copy_file_range", None)
    if cfr is None:
        return False
    copied = 0
    try:
        while copied < nbytes:
            n = int(
                cfr(
                    src_fd,
                    dst_fd,
                    nbytes - copied,
                    offset_src=src_off + copied,
                    offset_dst=dst_off + copied,
                )
            )
            if n <= 0:
                return False
            copied += n
    except OSError as exc:
        if exc.errno in _COPY_FILE_RANGE_FALLBACK_ERRNOS:
            return False
        raise
    return True


def stream_run_copy(
    src_fd: int,
    dst_fd: int,
    run: ContiguousRun,
    *,
    src_data_offset: int,
    dst_data_offset: int,
    row_bytes: int,
    tail_shape: tuple[int, ...],
    out_dtype: np.dtype[Any],
    buf_mv: memoryview | None,
    dst_lock: threading.Lock,
    allow_cfr: bool,
    on_chart_slice: Callable[[int, np.ndarray], None] | None,
    on_chunk_written: Callable[[int, int], None],
    on_chart_written: Callable[[int], None],
    chunk_bytes: int = BULK_COPY_CHUNK_BYTES,
    buf_state: list[memoryview] | None = None,
    lazy_buf_size: int | None = None,
) -> bool:
    """Copy one contiguous run in bounded chunks; return updated ``allow_cfr``."""
    eff_chunk_bytes = max(row_bytes, chunk_bytes)
    if buf_mv is not None:
        eff_chunk_bytes = min(eff_chunk_bytes, len(buf_mv))
    elif buf_state is not None and buf_state:
        buf_mv = buf_state[0]
        eff_chunk_bytes = min(eff_chunk_bytes, len(buf_mv))
    chunk_rows = max(1, eff_chunk_bytes // max(1, row_bytes))
    cur_cfr = allow_cfr and on_chart_slice is None
    chart_ptr = 0
    partial_chart_buf: tuple[int, bytearray, int, int] | None = None
    n_charts = len(run.charts)

    def _ensure_buf() -> memoryview:
        nonlocal buf_mv, chunk_rows
        if buf_mv is None:
            cap = (
                chunk_bytes
                if lazy_buf_size is None
                else min(chunk_bytes, lazy_buf_size)
            )
            target_bytes = (
                cap if buf_state is not None else min(run.row_count * row_bytes, cap)
            )
            want = max(row_bytes, target_bytes)
            buf_mv = memoryview(bytearray(want))
            if buf_state is not None:
                buf_state.append(buf_mv)
            chunk_rows = max(1, min(chunk_rows, len(buf_mv) // max(1, row_bytes)))
        return buf_mv

    rel_row = 0
    while rel_row < run.row_count:
        take_rows = min(chunk_rows, run.row_count - rel_row)
        nbytes = take_rows * row_bytes
        src_off = src_data_offset + (run.src_row_start + rel_row) * row_bytes
        dst_off = dst_data_offset + (run.dst_row_start + rel_row) * row_bytes

        used_cfr = False
        if cur_cfr:
            used_cfr = try_copy_file_range_chunk(
                src_fd, dst_fd, src_off, dst_off, nbytes
            )
            if not used_cfr:
                cur_cfr = False
        if not used_cfr:
            active_mv = _ensure_buf()
            take_rows = min(chunk_rows, run.row_count - rel_row)
            nbytes = take_rows * row_bytes
            pread_into_all(src_fd, active_mv, src_off, nbytes)
            pwrite_all(dst_fd, active_mv[:nbytes], dst_off, lock=dst_lock)

        advise_dontneed_range(src_fd, src_off, nbytes)
        on_chunk_written(dst_off, nbytes)

        chunk_end_row = rel_row + take_rows
        while chart_ptr < n_charts:
            t_idx, c_rel_start, c_rows = run.charts[chart_ptr]
            c_rel_end = c_rel_start + c_rows
            if c_rel_start >= chunk_end_row:
                break
            ov_start = max(c_rel_start, rel_row)
            ov_end = min(c_rel_end, chunk_end_row)
            if on_chart_slice is not None:
                assert buf_mv is not None
                b0 = (ov_start - rel_row) * row_bytes
                b1 = (ov_end - rel_row) * row_bytes
                if ov_start == c_rel_start and ov_end == c_rel_end:
                    on_chart_written(t_idx)
                    arr = np.frombuffer(buf_mv[b0:b1], dtype=out_dtype).reshape(
                        (c_rows, *tail_shape)
                    )
                    on_chart_slice(t_idx, arr)
                else:
                    if partial_chart_buf is None or partial_chart_buf[0] != t_idx:
                        partial_chart_buf = (
                            t_idx,
                            bytearray(c_rows * row_bytes),
                            c_rows,
                            0,
                        )
                    _, staging, total_c_rows, filled = partial_chart_buf
                    seg_len = b1 - b0
                    staging[filled : filled + seg_len] = buf_mv[b0:b1]
                    filled += seg_len
                    if ov_end == c_rel_end:
                        partial_chart_buf = None
                        on_chart_written(t_idx)
                        arr = np.frombuffer(staging, dtype=out_dtype).reshape(
                            (total_c_rows, *tail_shape)
                        )
                        on_chart_slice(t_idx, arr)
                    else:
                        partial_chart_buf = (t_idx, staging, total_c_rows, filled)
                        break
            elif ov_end == c_rel_end:
                on_chart_written(t_idx)
            if ov_end < c_rel_end:
                break
            chart_ptr += 1

        rel_row = chunk_end_row
    return cur_cfr


def copy_pooled_via_mmap_fallback(
    pooled_path: pathlib.Path,
    pairs: Sequence[tuple[int, int]],
    src_offsets: np.ndarray,
    *,
    on_slice: Callable[[int, np.ndarray], None],
    advise_dontneed_path: Callable[[pathlib.Path], object],
) -> None:
    """Fallback slice-wise reader when bulk contiguous copy declines ``pooled_path``."""
    src_mm: Any = None
    loaded_mm: Any = None
    slc: Any = None
    try:
        loaded_mm = np.load(pooled_path, mmap_mode="r", allow_pickle=False)
        src_mm = loaded_mm
        for s_idx, t_idx in pairs:
            s0, s1 = int(src_offsets[s_idx]), int(src_offsets[s_idx + 1])
            slc = loaded_mm[s0:s1]
            on_slice(t_idx, slc)
    except (OSError, ValueError, EOFError):
        pass
    finally:
        slc = None
        loaded_mm = None
        if src_mm is not None:
            mm_obj = getattr(src_mm, "_mmap", None)
            if mm_obj is not None:
                with contextlib.suppress(OSError, ValueError):
                    mm_obj.close()
            del src_mm
        advise_dontneed_path(pooled_path)


def copy_pooled_shard_to_target(
    pooled_path: pathlib.Path,
    pairs: Sequence[tuple[int, int]],
    src_offsets: np.ndarray,
    *,
    pooled_writer: Any | None,
    on_ram_slice: Callable[[int, np.ndarray], None],
    on_chart_copied: Callable[[int, np.ndarray | None], None],
    on_chart_slice: Callable[[int, np.ndarray], None] | None,
    advise_dontneed_path: Callable[[pathlib.Path], object],
) -> int:
    """Copy ``pairs`` from ``pooled_path`` via bulk streaming or mmap fallback.

    Returns the count of target charts newly populated by this call.
    """
    bulk_handled = False
    copied = 0
    if pooled_writer is not None:
        already = {t_idx for _, t_idx in pairs if pooled_writer.has_chart(t_idx)}
        try:
            bulk_handled = bool(
                pooled_writer.copy_from_pooled_npy(
                    pooled_path,
                    pairs,
                    src_offsets,
                    on_chart_slice=on_chart_slice,
                )
            )
        except (OSError, ValueError, EOFError):
            bulk_handled = True
        if bulk_handled:
            for _, t_idx in pairs:
                if t_idx not in already and pooled_writer.has_chart(t_idx):
                    copied += 1
            return copied

    def _write_fallback(t_idx: int, slc: np.ndarray) -> None:
        nonlocal copied
        if pooled_writer is not None and pooled_writer.is_streaming:
            pooled_writer.write_chart(t_idx, slc)
            wrote_ok = bool(pooled_writer.has_chart(t_idx))
        else:
            arr = np.array(slc, copy=True)
            arr.setflags(write=False)
            if pooled_writer is not None:
                pooled_writer.write_chart(t_idx, arr)
                wrote_ok = (
                    bool(pooled_writer.has_chart(t_idx))
                    if pooled_writer.is_streaming
                    else True
                )
            else:
                on_ram_slice(t_idx, arr)
                wrote_ok = True
        if wrote_ok:
            copied += 1
            on_chart_copied(t_idx, slc)

    copy_pooled_via_mmap_fallback(
        pooled_path,
        pairs,
        src_offsets,
        on_slice=_write_fallback,
        advise_dontneed_path=advise_dontneed_path,
    )
    return copied


__all__ = [
    "BULK_COPY_CHUNK_BYTES",
    "ContiguousRun",
    "advise_dontneed_range",
    "advise_sequential",
    "coalesce_contiguous_runs",
    "coalesce_ranges",
    "copy_pooled_shard_to_target",
    "copy_pooled_via_mmap_fallback",
    "flush_and_drop_ranges",
    "pread_into_all",
    "pwrite_all",
    "raw_bytes_view",
    "read_npy_data_layout",
    "stream_run_copy",
    "sync_fd",
    "try_copy_file_range_chunk",
    "write_npy_header",
]
