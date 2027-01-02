"""Sidecar file I/O, budget checks, and mmap attachment for q8 pooled caches."""

from __future__ import annotations

import contextlib
import math
import os
import pathlib
import threading
from collections.abc import Sequence
from typing import Any

import numpy as np

from stepcovnet.core import disk_cache
from stepcovnet.stage2.datasets import aux_pooled_budget, aux_pooled_io

DEFAULT_POOLED_Q8_BLOCK_SIZE = 64
POOLED_Q8_SUFFIX = ".pooled_q8.npy"
POOLED_Q8_SCALE_SUFFIX = ".pooled_q8_scale.npy"
AUX_CACHE_SUFFIXES = (
    ".core.npz",
    ".pooled.npy",
    POOLED_Q8_SUFFIX,
    POOLED_Q8_SCALE_SUFFIX,
)
CONVERT_CHUNK_BYTES = 64 * 1024 * 1024
DEFAULT_MIN_POOLED_CACHE_FREE_BYTES = 8 * 1024 * 1024 * 1024
_GIB_FLOAT = float(1024**3)


def quant_block_size(
    last_dim: int,
    block_size: int = DEFAULT_POOLED_Q8_BLOCK_SIZE,
) -> int:
    """Return effective quantization block size along the trailing axis ``D``."""
    d_val = int(last_dim)
    b_val = int(block_size)
    if d_val > 0 and b_val > 0 and d_val % b_val == 0:
        return b_val
    return max(1, d_val)


def _pooled_base_name(pooled_path: pathlib.Path) -> str:
    name = pooled_path.name
    return (
        name[: -len(".pooled.npy")]
        if name.endswith(".pooled.npy")
        else pooled_path.stem
    )


def quantized_sidecar_paths(
    pooled_path: pathlib.Path,
) -> tuple[pathlib.Path, pathlib.Path]:
    """Return ``(<stem>.pooled_q8.npy, <stem>.pooled_q8_scale.npy)`` paths."""
    base = _pooled_base_name(pooled_path)
    return (
        pooled_path.with_name(f"{base}{POOLED_Q8_SUFFIX}"),
        pooled_path.with_name(f"{base}{POOLED_Q8_SCALE_SUFFIX}"),
    )


def _sidecars_match(
    pooled_path: pathlib.Path,
    q_path: pathlib.Path,
    scale_path: pathlib.Path,
    *,
    expected_q_shape: tuple[int, ...],
    expected_scale_shape: tuple[int, ...],
) -> bool:
    """Return True when both q8 sidecars are fresh and match expected headers."""
    try:
        if not (q_path.is_file() and scale_path.is_file()):
            return False
        pooled_mtime = pooled_path.stat().st_mtime_ns
        if (
            q_path.stat().st_mtime_ns < pooled_mtime
            or scale_path.stat().st_mtime_ns < pooled_mtime
        ):
            return False
    except OSError:
        return False
    q_layout = aux_pooled_io.read_npy_data_layout(q_path)
    sc_layout = aux_pooled_io.read_npy_data_layout(scale_path)
    return (
        q_layout is not None
        and sc_layout is not None
        and q_layout[0] == expected_q_shape
        and q_layout[1] == np.dtype(np.int8)
        and not q_layout[3]
        and sc_layout[0] == expected_scale_shape
        and sc_layout[1] == np.dtype(np.float16)
        and not sc_layout[3]
    )


def _close_mmap(arr: Any) -> None:
    mm = getattr(arr, "_mmap", None)
    if mm is not None:
        with contextlib.suppress(OSError, ValueError):
            mm.close()


def unlink_quantized_sidecars(pooled_path: pathlib.Path) -> list[pathlib.Path]:
    """Delete any ``.pooled_q8.npy`` / ``.pooled_q8_scale.npy`` sidecars."""
    q_path, scale_path = quantized_sidecar_paths(pooled_path)
    for sidecar in (q_path, scale_path):
        with contextlib.suppress(OSError):
            sidecar.unlink(missing_ok=True)
    return [q_path.resolve(), scale_path.resolve()]


def touch_pooled_with_sidecars(pooled_path: pathlib.Path) -> None:
    """Touch ``pooled_path`` and keep any fresh q8 sidecars at least as new."""
    q_path, scale_path = quantized_sidecar_paths(pooled_path)
    had_fresh_sidecars = False
    try:
        if q_path.is_file() and scale_path.is_file():
            pooled_mtime = pooled_path.stat().st_mtime_ns
            had_fresh_sidecars = (
                q_path.stat().st_mtime_ns >= pooled_mtime
                and scale_path.stat().st_mtime_ns >= pooled_mtime
            )
    except OSError:
        had_fresh_sidecars = False
    pooled_touched = disk_cache.touch_cache_hit(pooled_path)
    if had_fresh_sidecars:
        min_interval = (
            0.0 if pooled_touched else disk_cache.DEFAULT_HIT_TOUCH_INTERVAL_SECONDS
        )
        for sidecar in (q_path, scale_path):
            disk_cache.touch_cache_hit(sidecar, min_interval_seconds=min_interval)


def ensure_quantized_pooled_cache(
    pooled_path: pathlib.Path,
    *,
    block_size: int = DEFAULT_POOLED_Q8_BLOCK_SIZE,
    chunk_bytes: int = CONVERT_CHUNK_BYTES,
    min_free_bytes: int = DEFAULT_MIN_POOLED_CACHE_FREE_BYTES,
    suffixes: tuple[str, ...] = AUX_CACHE_SUFFIXES,
    is_dual_ssl: bool = False,
) -> tuple[pathlib.Path, pathlib.Path] | None:
    """Build or reuse block-64 ``int8`` sidecars for a ``float16`` ``.pooled.npy``.

    Streams the source file in bounded chunks with ``O(1)`` RAM, evicting each
    finished source chunk via ``POSIX_FADV_DONTNEED`` so the smaller ``q8``
    sidecar stays hot in OS page cache.
    """
    from stepcovnet.stage2.datasets import aux_pooled_q8  # noqa: PLC0415

    layout = aux_pooled_io.read_npy_data_layout(pooled_path)
    if layout is None:
        return None
    shape, src_dtype, src_data_off, fortran_order = layout
    if fortran_order or len(shape) < 3 or src_dtype != np.dtype(np.float16):
        return None

    total_rows = int(shape[0])
    tail_shape = tuple(int(d) for d in shape[1:])
    eff_block = quant_block_size(tail_shape[-1], block_size)
    n_blocks = tail_shape[-1] // eff_block
    scale_tail = (*tail_shape[:-1], n_blocks)
    scale_shape = (total_rows, *scale_tail)
    q_path, scale_path = quantized_sidecar_paths(pooled_path)
    if _sidecars_match(
        pooled_path,
        q_path,
        scale_path,
        expected_q_shape=shape,
        expected_scale_shape=scale_shape,
    ):
        return (q_path, scale_path)

    src_row_elems = math.prod(tail_shape)
    sc_row_elems = math.prod(scale_tail)
    src_row_bytes = src_row_elems * int(src_dtype.itemsize)
    q_row_bytes = src_row_elems
    sc_row_bytes = sc_row_elems * 2

    base = _pooled_base_name(pooled_path)
    core_path = pooled_path.with_name(f"{base}.core.npz")
    est_bytes = total_rows * (q_row_bytes + sc_row_bytes)
    stale_bytes = disk_cache.safe_file_size(q_path) + disk_cache.safe_file_size(
        scale_path
    )
    max_cache_bytes = aux_pooled_budget.resolve_pooled_cache_max_bytes(
        is_dual_ssl=is_dual_ssl,
        env_var=disk_cache.AUX_CACHE_MAX_GIB_ENV_VAR,
        default_gib=disk_cache.DEFAULT_AUX_CACHE_MAX_GIB,
    )
    if not aux_pooled_budget.check_pooled_write_budget(
        pooled_path.parent,
        pooled_nbytes=est_bytes,
        stale_bytes=stale_bytes,
        max_cache_bytes=max_cache_bytes,
        min_free_bytes=min_free_bytes,
        suffixes=suffixes,
        protected_filenames=(pooled_path, core_path, q_path, scale_path),
        action="Quantizing .pooled.npy to int8 sidecars",
        fallback="fell back to fp16 mmap",
        remedy="persist quantized sidecars",
        max_gib_env_var=disk_cache.AUX_CACHE_MAX_GIB_ENV_VAR,
    ):
        return None

    pid = os.getpid()
    tid = threading.get_ident()
    q_tmp = q_path.with_name(f".{q_path.name}.{pid}.{tid}.tmp")
    sc_tmp = scale_path.with_name(f".{scale_path.name}.{pid}.{tid}.tmp")
    ob = getattr(os, "O_BINARY", 0)
    src_fd: int | None = None
    q_fd: int | None = None
    sc_fd: int | None = None
    q_replaced = False
    committed = False
    try:
        src_fd = os.open(str(pooled_path), os.O_RDONLY | ob)
        aux_pooled_io.advise_sequential(src_fd)
        flags = os.O_RDWR | os.O_CREAT | os.O_TRUNC | ob
        q_fd = os.open(str(q_tmp), flags, 0o644)
        sc_fd = os.open(str(sc_tmp), flags, 0o644)
        q_data_off = aux_pooled_io.write_npy_header(q_fd, shape, np.dtype(np.int8))
        sc_data_off = aux_pooled_io.write_npy_header(
            sc_fd, scale_shape, np.dtype(np.float16)
        )
        chunk_rows = max(1, int(chunk_bytes) // max(1, src_row_bytes))
        buf = bytearray(min(total_rows, chunk_rows) * src_row_bytes)
        buf_mv = memoryview(buf)
        row = 0
        while row < total_rows:
            take = min(chunk_rows, total_rows - row)
            nbytes = take * src_row_bytes
            src_off = src_data_off + row * src_row_bytes
            aux_pooled_io.pread_into_all(src_fd, buf_mv, src_off, nbytes)
            chunk_arr = np.frombuffer(buf_mv[:nbytes], dtype=src_dtype).reshape(
                (take, *tail_shape)
            )
            q_chunk, sc_chunk = aux_pooled_q8.quantize_chunk_blockwise(
                chunk_arr, eff_block
            )
            aux_pooled_io.pwrite_all(
                q_fd,
                aux_pooled_io.raw_bytes_view(q_chunk),
                q_data_off + row * q_row_bytes,
            )
            aux_pooled_io.pwrite_all(
                sc_fd,
                aux_pooled_io.raw_bytes_view(sc_chunk),
                sc_data_off + row * sc_row_bytes,
            )
            aux_pooled_io.advise_dontneed_range(src_fd, src_off, nbytes)
            row += take
        aux_pooled_io.sync_fd(q_fd)
        aux_pooled_io.sync_fd(sc_fd)
        os.close(q_fd)
        q_fd = None
        os.close(sc_fd)
        sc_fd = None
        q_tmp.replace(q_path)
        q_replaced = True
        sc_tmp.replace(scale_path)
        committed = True
        if stale_bytes > 0:
            disk_cache.measure_dir_bytes(pooled_path.parent, suffixes=suffixes)
        else:
            q_nbytes = disk_cache.safe_file_size(q_path)
            sc_nbytes = disk_cache.safe_file_size(scale_path)
            disk_cache.record_cache_write(
                pooled_path.parent, q_nbytes + sc_nbytes, suffixes=suffixes
            )
        aux_pooled_io.advise_dontneed_range(src_fd, 0, 0, full_file=True)
        return (q_path, scale_path)
    except (OSError, ValueError, EOFError):
        return None
    finally:
        for fd in (q_fd, sc_fd, src_fd):
            if fd is not None:
                with contextlib.suppress(OSError):
                    os.close(fd)
        with contextlib.suppress(OSError):
            q_tmp.unlink(missing_ok=True)
        with contextlib.suppress(OSError):
            sc_tmp.unlink(missing_ok=True)
        if q_replaced and not committed:
            unlink_quantized_sidecars(pooled_path)


def attach_quantized_pooled_bundle(
    pooled_path: pathlib.Path,
    charts: Sequence[Any],
    *,
    expected_counts: np.ndarray,
    total_steps: int,
    r_key: int,
    block_size: int = DEFAULT_POOLED_Q8_BLOCK_SIZE,
    is_dual_ssl: bool = False,
) -> tuple[list[tuple[pathlib.Path, int]], int] | None:
    """Ensure, validate, mmap-open, and attach ``QuantizedPooledView`` slices.

    Returns ``(registered_paths_with_sizes, combined_bytes)`` on success, or
    ``None`` when quantization cannot proceed (caller falls back to fp16).
    """
    from stepcovnet.stage2.datasets import aux_pooled_q8  # noqa: PLC0415

    sidecars = ensure_quantized_pooled_cache(
        pooled_path, block_size=block_size, is_dual_ssl=is_dual_ssl
    )
    if sidecars is None:
        return None
    q_path, scale_path = sidecars
    try:
        q_all = np.load(q_path, mmap_mode="r", allow_pickle=False)
        sc_all = np.load(scale_path, mmap_mode="r", allow_pickle=False)
    except (OSError, ValueError, EOFError):
        unlink_quantized_sidecars(pooled_path)
        return None

    eff_block = (
        quant_block_size(int(q_all.shape[-1]), block_size) if q_all.ndim >= 3 else 1
    )
    if (
        q_all.ndim < 3
        or int(q_all.shape[0]) != total_steps
        or int(q_all.shape[1]) != 2
        or q_all.dtype != np.dtype(np.int8)
        or sc_all.shape != (*q_all.shape[:-1], int(q_all.shape[-1]) // eff_block)
        or sc_all.dtype != np.dtype(np.float16)
    ):
        _close_mmap(q_all)
        _close_mmap(sc_all)
        unlink_quantized_sidecars(pooled_path)
        return None

    q_size = int(q_path.stat().st_size)
    sc_size = int(scale_path.stat().st_size)
    offsets = np.zeros(len(charts) + 1, dtype=np.int64)
    np.cumsum(expected_counts, out=offsets[1:])
    for i, chart in enumerate(charts):
        start, end = int(offsets[i]), int(offsets[i + 1])
        chart._ddcl_mert_pooled_cache = (
            r_key,
            aux_pooled_q8.QuantizedPooledView(
                q_all[start:end], sc_all[start:end], eff_block
            ),
        )
    return (
        [(q_path.resolve(), q_size), (scale_path.resolve(), sc_size)],
        q_size + sc_size,
    )


def try_attach_q8_pooled(
    pooled_path: pathlib.Path,
    charts: Sequence[Any],
    *,
    expected_counts: np.ndarray,
    total_steps: int,
    r_key: int,
    size_bytes: int,
    avail_before: int | None,
    headroom_bytes: int,
    allow_prewarm: bool,
    register_active_mmap: bool,
    active_lock: Any,
    active_mmaps: dict[pathlib.Path, int],
    spawn_prewarm: Any,
    advise_dontneed: Any,
    is_dual_ssl: bool = False,
) -> bool:
    """Attach block-64 ``int8`` mmap sidecars, register them, and log status."""
    attached = attach_quantized_pooled_bundle(
        pooled_path,
        charts,
        expected_counts=expected_counts,
        total_steps=total_steps,
        r_key=r_key,
        is_dual_ssl=is_dual_ssl,
    )
    if attached is None:
        return False
    reg_items, q8_total_bytes = attached
    if register_active_mmap:
        with active_lock:
            active_mmaps.pop(pooled_path.resolve(), None)
            for reg_p, reg_sz in reg_items:
                active_mmaps[reg_p] = reg_sz
    prewarm_started = False
    if allow_prewarm:
        for reg_p, reg_sz in reg_items:
            if (
                spawn_prewarm(reg_p, size_bytes=reg_sz, avail_bytes=avail_before)
                is not None
            ):
                prewarm_started = True
    dropped = advise_dontneed(pooled_path)
    avail_str = (
        f"{avail_before / _GIB_FLOAT:.2f}GiB" if avail_before is not None else "unknown"
    )
    print(
        f"[selection_aux] pooled load mode=mmap-q8 "
        f"size={q8_total_bytes / _GIB_FLOAT:.2f}GiB "
        f"(from {size_bytes / _GIB_FLOAT:.2f}GiB fp16) avail={avail_str} "
        f"headroom={headroom_bytes / _GIB_FLOAT:.1f}GiB fadvise_dontneed={dropped}"
        f"{' bg_prewarm=True' if prewarm_started else ''}",
        flush=True,
    )
    return True


__all__ = [
    "AUX_CACHE_SUFFIXES",
    "CONVERT_CHUNK_BYTES",
    "DEFAULT_MIN_POOLED_CACHE_FREE_BYTES",
    "DEFAULT_POOLED_Q8_BLOCK_SIZE",
    "POOLED_Q8_SCALE_SUFFIX",
    "POOLED_Q8_SUFFIX",
    "attach_quantized_pooled_bundle",
    "ensure_quantized_pooled_cache",
    "quant_block_size",
    "quantized_sidecar_paths",
    "touch_pooled_with_sidecars",
    "try_attach_q8_pooled",
    "unlink_quantized_sidecars",
]
