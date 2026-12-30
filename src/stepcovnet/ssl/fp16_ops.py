"""F16C/AVX2 float16 SIMD helpers and POSIX slow-mmap mount detection."""

from __future__ import annotations

import functools
import importlib
import os
import pathlib
import re
from typing import Any

import numpy as np

_SLOW_MMAP_FSTYPES: frozenset[str] = frozenset(
    {"9p", "drvfs", "cifs", "smb3", "nfs", "nfs4", "fuse.sshfs"}
)
_MOUNT_ESCAPE_RE = re.compile(r"\\([0-7]{3})")
_DRVFS_MOUNT_RE = re.compile(r"^/mnt/[A-Za-z](?:/|$)")


@functools.cache
def _get_torch() -> Any | None:
    """Lazily import ``torch`` so torch-free CPU environments stay importable."""
    try:
        return importlib.import_module("torch")
    except ImportError:
        return None


def _unescape_mount_point(raw: str) -> str:
    """Decode octal escapes (e.g. ``\\040``) in ``/proc/mounts`` paths."""
    return _MOUNT_ESCAPE_RE.sub(lambda m: chr(int(m.group(1), 8)), raw)


def _read_mount_table() -> tuple[tuple[str, str], ...]:
    """Return ``(mount_point, fstype)`` pairs parsed from ``/proc/mounts``."""
    mounts_path = pathlib.Path("/proc/mounts")
    try:
        text = mounts_path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return ()
    entries: list[tuple[str, str]] = []
    for line in text.splitlines():
        parts = line.split()
        if len(parts) < 3:
            continue
        entries.append((_unescape_mount_point(parts[1]), parts[2].lower()))
    return tuple(entries)


@functools.cache
def _cached_mount_table() -> tuple[tuple[str, str], ...]:
    """Cached mount table for hot-path ``is_slow_mmap_path`` checks."""
    return _read_mount_table()


def clear_mount_table_cache() -> None:
    """Clear the cached ``/proc/mounts`` table used by :func:`is_slow_mmap_path`."""
    _cached_mount_table.cache_clear()


def _match_mount_entry(
    posix_path: str,
    table: tuple[tuple[str, str], ...],
) -> tuple[str, str] | None:
    """Return the longest component-boundary mount entry covering ``posix_path``."""
    best: tuple[str, str] | None = None
    best_len = -1
    for mount_point, fstype in table:
        norm_mount = mount_point.rstrip("/") or "/"
        if norm_mount == "/":
            matched = posix_path.startswith("/")
        else:
            matched = posix_path == norm_mount or posix_path.startswith(
                norm_mount + "/"
            )
        if matched and len(norm_mount) >= best_len:
            best = (norm_mount, fstype)
            best_len = len(norm_mount)
    return best


def is_slow_mmap_path(path: str | pathlib.Path) -> bool:
    """Return True on POSIX when ``path`` resides on a slow 9P/DrvFs/network mount.

    Random 4 KiB ``mmap_mode="r"`` page faults over WSL2 9P (``/mnt/c/...``)
    and network filesystems are ~8x slower than sequential ``np.load``.
    Resolves symlinks before matching ``/proc/mounts``; falls back to the
    ``/mnt/<letter>/`` DrvFs heuristic when ``/proc/mounts`` is unavailable or
    only matches the root mount ``"/"`` (e.g. non-WSL Linux CI runners).
    """
    if os.name != "posix":
        return False
    resolved = pathlib.Path(path).resolve(strict=False).as_posix()
    match = _match_mount_entry(resolved, _cached_mount_table())
    if match is not None:
        mount_point, fstype = match
        if fstype in _SLOW_MMAP_FSTYPES:
            return True
        if mount_point != "/":
            return False
    return bool(_DRVFS_MOUNT_RE.match(resolved))


def _to_writable_f16(arr: np.ndarray) -> np.ndarray:
    """Return a writable C-contiguous ``float16`` view or copy (zero warnings)."""
    if arr.dtype != np.float16:
        raise ValueError(f"expected float16 array, got dtype={arr.dtype}")
    if arr.flags.c_contiguous and arr.flags.writeable:
        return arr
    return np.array(arr, dtype=np.float16, copy=True, order="C")


def fast_fp16_to_f32(arr: np.ndarray) -> np.ndarray:
    """Convert ``float16`` array to ``float32`` via F16C/AVX2 PyTorch kernels.

    Passes non-``float16`` arrays through via ``np.asarray(..., dtype=np.float32)``
    and falls back to NumPy when ``torch`` is unavailable.
    """
    if arr.dtype != np.float16:
        return np.asarray(arr, dtype=np.float32)
    if arr.size == 0:
        return np.empty(arr.shape, dtype=np.float32)
    torch_mod = _get_torch()
    if torch_mod is None:
        return np.asarray(arr, dtype=np.float32)
    return torch_mod.from_numpy(_to_writable_f16(arr)).float().numpy()


def fast_fp16_mean_f32(arr: np.ndarray, axis: int) -> np.ndarray:
    """Compute exact ``float32`` mean along ``axis`` using F16C/AVX2 for ``float16``."""
    if arr.dtype != np.float16 or arr.size == 0:
        return arr.mean(axis=axis, dtype=np.float32)
    torch_mod = _get_torch()
    if torch_mod is None:
        return arr.mean(axis=axis, dtype=np.float32)
    return (
        torch_mod.from_numpy(_to_writable_f16(arr)).float().mean(dim=int(axis)).numpy()
    )


def fast_fp16_pre_post_mean(
    wins: np.ndarray,
    mid: int,
    *,
    out_dtype: Any = None,
) -> np.ndarray:
    """Compute ``(N, 2, *tail)`` pre (``[:mid+1]``) / post (``[mid:]``) means.

    Converts ``float16`` windows once via F16C/AVX2 instead of copying
    non-contiguous ``pre``/``post`` slices separately.
    """
    eff_dtype = np.dtype(wins.dtype if out_dtype is None else out_dtype)
    torch_mod = _get_torch() if (wins.dtype == np.float16 and wins.size > 0) else None
    if torch_mod is None:
        pre = wins[:, : mid + 1, ...].mean(axis=1, dtype=np.float32)
        post = wins[:, mid:, ...].mean(axis=1, dtype=np.float32)
        return np.stack([pre, post], axis=1).astype(eff_dtype, copy=False)
    t = torch_mod.from_numpy(_to_writable_f16(wins)).float()
    pooled = torch_mod.stack(
        [t[:, : mid + 1, ...].mean(dim=1), t[:, mid:, ...].mean(dim=1)],
        dim=1,
    )
    if eff_dtype == np.float16:
        return pooled.half().numpy()
    return pooled.numpy().astype(eff_dtype, copy=False)


def fast_fp16_frame_norms(
    arr: np.ndarray,
    *,
    chunk_frames: int = 2048,
) -> np.ndarray:
    """Compute per-frame ``float32`` L2 norms in bounded chunks."""
    n_frames = int(arr.shape[0])
    norms = np.empty((n_frames,), dtype=np.float32)
    if n_frames == 0:
        return norms
    step = max(1, int(chunk_frames))
    torch_mod = _get_torch() if arr.dtype == np.float16 else None
    if torch_mod is None:
        for start in range(0, n_frames, step):
            end = min(n_frames, start + step)
            chunk = np.asarray(arr[start:end], dtype=np.float32).reshape(
                end - start, -1
            )
            norms[start:end] = np.linalg.norm(chunk, axis=-1)
        return norms
    t_norms = torch_mod.from_numpy(norms)
    for start in range(0, n_frames, step):
        end = min(n_frames, start + step)
        t_in = torch_mod.from_numpy(_to_writable_f16(arr[start:end])).reshape(
            end - start, -1
        )
        torch_mod.linalg.vector_norm(t_in.float(), dim=-1, out=t_norms[start:end])
    return norms


def _l2_normalize_np(arr: np.ndarray, eps: float = 1e-8) -> np.ndarray:
    """Row-normalize ``arr`` along its last axis in ``float32``."""
    norms = np.linalg.norm(arr, axis=-1, keepdims=True)
    return (arr / np.maximum(norms, np.float32(eps))).astype(np.float32, copy=False)


def fast_fp16_boxcar_unit_embs(
    arr: np.ndarray,
    *,
    pad_half: int = 5,
) -> np.ndarray:
    """Compute L2-normalized ``(2*pad_half+1)``-frame boxcar embeddings.

    Fuses F16C/AVX2 widening into the edge-padded buffer for ``float16`` inputs
    when ``torch`` is available; computes directly in ``float32`` for
    non-``float16`` inputs (avoiding downcast overflow) or torch-free runtimes.
    """
    half = int(pad_half)
    if half < 0:
        raise ValueError(f"pad_half must be >= 0, got {pad_half}")
    n_frames = int(arr.shape[0])
    if n_frames == 0:
        feat_dim = int(np.prod(arr.shape[1:])) if arr.ndim > 1 else 1
        return np.zeros((0, feat_dim), dtype=np.float32)
    win_len = 2 * half + 1
    torch_mod = _get_torch() if arr.dtype == np.float16 else None
    if torch_mod is None:
        f32 = np.asarray(arr, dtype=np.float32)
        padded = np.empty((n_frames + 2 * half, *f32.shape[1:]), dtype=np.float32)
        padded[half : half + n_frames] = f32
        if half > 0:
            padded[:half] = f32[0]
            padded[half + n_frames :] = f32[-1]
        win_np = np.zeros_like(f32)
        for off in range(win_len):
            win_np += padded[off : off + n_frames]
        win_np *= np.float32(1.0 / float(win_len))
        if win_np.ndim == 3:
            win_np = _l2_normalize_np(win_np).reshape(n_frames, -1)
        return _l2_normalize_np(win_np)
    t = torch_mod.from_numpy(_to_writable_f16(arr))
    padded = torch_mod.empty(
        (n_frames + 2 * half, *t.shape[1:]), dtype=torch_mod.float32
    )
    padded[half : half + n_frames].copy_(t)
    if half > 0:
        padded[:half] = padded[half]
        padded[half + n_frames :] = padded[half + n_frames - 1]
    win = torch_mod.zeros((n_frames, *t.shape[1:]), dtype=torch_mod.float32)
    for off in range(win_len):
        win.add_(padded[off : off + n_frames])
    win.mul_(1.0 / float(win_len))
    if win.ndim == 3:
        norms3 = torch_mod.linalg.vector_norm(win, dim=-1, keepdim=True).clamp_min_(
            1e-8
        )
        win.div_(norms3)
        win = win.reshape(n_frames, -1)
    norms = torch_mod.linalg.vector_norm(win, dim=-1, keepdim=True).clamp_min_(1e-8)
    win.div_(norms)
    return win.numpy()


__all__ = [
    "clear_mount_table_cache",
    "fast_fp16_boxcar_unit_embs",
    "fast_fp16_frame_norms",
    "fast_fp16_mean_f32",
    "fast_fp16_pre_post_mean",
    "fast_fp16_to_f32",
    "is_slow_mmap_path",
]
