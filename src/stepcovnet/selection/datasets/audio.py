"""Song-level audio feature caching, step window gathering, and audio corruption."""

from __future__ import annotations

from typing import Any

import numpy as np

from stepcovnet.selection import constants
from stepcovnet.ssl import cache as ssl_cache

_SongAudioCache = ssl_cache.BoundedArrayLruCache
MAX_DUAL_SSL_FRAME_DIFF = 4


def concat_dual_ssl_arrays(
    primary: np.ndarray,
    secondary: np.ndarray,
    *,
    audio_path: str = "",
    primary_suffix: str = "",
    secondary_suffix: str = "",
    dtype: Any = None,
) -> np.ndarray:
    """Validate frame alignment and concatenate primary and secondary SSL arrays.

    Args:
        primary: Primary 100 Hz SSL array ``(F1, D1)``.
        secondary: Secondary 100 Hz SSL array ``(F2, D2)``.
        audio_path: Optional source audio path for error context.
        primary_suffix: Optional primary cache suffix for error context.
        secondary_suffix: Optional secondary cache suffix for error context.
        dtype: Optional output numpy dtype (e.g. ``np.float16`` or ``np.float32``).

    Returns:
        Concatenated 2D array of shape ``(min(F1, F2), D1 + D2)``.

    Raises:
        ValueError: If inputs are not 2D or ``abs(F1 - F2) > MAX_DUAL_SSL_FRAME_DIFF``.
    """
    if primary.ndim != 2 or secondary.ndim != 2:
        raise ValueError(
            "Dual-SSL arrays must be 2D (frames, dim); "
            f"got primary={primary.shape!r} and secondary={secondary.shape!r}"
        )
    f1, f2 = int(primary.shape[0]), int(secondary.shape[0])
    if abs(f1 - f2) > MAX_DUAL_SSL_FRAME_DIFF:
        label = f" for {audio_path}" if audio_path else ""
        p_lbl = primary_suffix or "primary"
        s_lbl = secondary_suffix or "secondary"
        raise ValueError(
            f"Dual-SSL frame count mismatch{label}: "
            f"{p_lbl}={f1} vs {s_lbl}={f2} "
            f"(|F1 - F2|={abs(f1 - f2)} > {MAX_DUAL_SSL_FRAME_DIFF})"
        )
    min_frames = min(f1, f2)
    out = np.concatenate([primary[:min_frames], secondary[:min_frames]], axis=-1)
    if dtype is not None:
        return out.astype(dtype, copy=False)
    return out


def gather_step_audio_windows(
    song_audio: np.ndarray,
    times_sec: np.ndarray,
    *,
    radius: int,
    hop_sec: float = constants.MEL_HOP_SEC,
) -> np.ndarray:
    """Extract ``(N, 2*radius+1, ...)`` audio slices centered on ``times_sec``.

    Out-of-bounds frames before track start or past track end are zero-padded.

    Args:
        song_audio: 100 Hz song feature array with time on axis 0, shape
            ``(F, 80, 3)`` for log-mel or ``(F, D)`` for MERT.
        times_sec: Step timestamps in seconds, shape ``(N,)``.
        radius: Number of past and future frames around each step frame.
        hop_sec: Frame hop in seconds (default ``0.01`` = 100 Hz).

    Returns:
        Float32 array of shape ``(N, 2*radius+1, *song_audio.shape[1:])``.
    """
    n_steps = int(times_sec.shape[0])
    win_len = 2 * int(radius) + 1
    tail_shape = song_audio.shape[1:]
    out_dtype = (
        song_audio.dtype if np.issubdtype(song_audio.dtype, np.floating) else np.float32
    )
    if n_steps == 0:
        return np.zeros((0, win_len, *tail_shape), dtype=out_dtype)

    n_frames = int(song_audio.shape[0])
    center_idx = np.rint(
        np.asarray(times_sec, dtype=np.float64) / float(hop_sec)
    ).astype(np.int64)
    offsets = np.arange(-int(radius), int(radius) + 1, dtype=np.int64)
    grid = center_idx[:, np.newaxis] + offsets[np.newaxis, :]  # (N, win_len)
    valid = (grid >= 0) & (grid < n_frames)
    clipped = np.clip(grid, 0, max(0, n_frames - 1))

    out = song_audio[clipped].astype(out_dtype, copy=False)
    if not np.all(valid):
        mask_shape = valid.shape + (1,) * len(tail_shape)
        out *= valid.reshape(mask_shape).astype(out_dtype)
    return out


def gather_ddcl_mert_pooled_windows(
    song_audio: np.ndarray,
    times_sec: np.ndarray,
    *,
    radius: int,
    hop_sec: float = constants.MEL_HOP_SEC,
) -> np.ndarray:
    """Gather pre-pooled ``(N, 2, D)`` pre/post onset MERT means for DDCL.

    Computes the exact pre-onset (``[:mid+1]``) and post-onset (``[mid:]``)
    frame means expected by :class:`models._DdclStepMertBranch` on CPU so DDCL
    batches transfer ``7.5x`` fewer floats per step when ``radius=7``.

    Args:
        song_audio: 100 Hz MERT feature array ``(F, D)``.
        times_sec: Step timestamps in seconds, shape ``(N,)``.
        radius: Frame radius around each step.
        hop_sec: Frame hop in seconds (default ``0.01`` = 100 Hz).

    Returns:
        Array of shape ``(N, 2, *song_audio.shape[1:])`` preserving floating
        ``song_audio.dtype``.
    """
    wins = gather_step_audio_windows(
        song_audio, times_sec, radius=radius, hop_sec=hop_sec
    )
    out_dtype = wins.dtype
    if wins.shape[0] == 0:
        return np.zeros((0, 2, *wins.shape[2:]), dtype=out_dtype)
    mid = int(wins.shape[1]) // 2
    pre = wins[:, : mid + 1, ...].mean(axis=1, dtype=np.float32)
    post = wins[:, mid:, ...].mean(axis=1, dtype=np.float32)
    return np.stack([pre, post], axis=1).astype(out_dtype, copy=False)


def ddcl_mert_pooled_from_means(
    song_audio: np.ndarray,
    times_sec: np.ndarray,
    pre: np.ndarray,
    post: np.ndarray,
    *,
    radius: int,
    hop_sec: float = constants.MEL_HOP_SEC,
) -> np.ndarray:
    """Assemble ``(N, 2, *D)`` DDCL MERT pooled windows from precomputed means.

    Reuses in-bounds ``(pre, post)`` means computed at the same ``radius >= 1``
    and delegates only zero-padded boundary steps (if any) to
    :func:`gather_ddcl_mert_pooled_windows` for bit-exact boundary parity.

    Args:
        song_audio: 100 Hz MERT feature array ``(F, ...)``.
        times_sec: Step timestamps in seconds, shape ``(N,)``.
        pre: Precomputed float32 pre-onset means ``(N, D_flat)``.
        post: Precomputed float32 post-onset means ``(N, D_flat)``.
        radius: Frame radius around each step (must be ``>= 1``).
        hop_sec: Frame hop in seconds (default ``0.01`` = 100 Hz).

    Returns:
        Array of shape ``(N, 2, *song_audio.shape[1:])`` preserving floating
        ``song_audio.dtype``.
    """
    out_dtype = (
        song_audio.dtype if np.issubdtype(song_audio.dtype, np.floating) else np.float32
    )
    tail_shape = song_audio.shape[1:]
    times = np.asarray(times_sec, dtype=np.float64).reshape(-1)
    n_steps = int(times.shape[0])
    if n_steps == 0:
        return np.zeros((0, 2, *tail_shape), dtype=out_dtype)

    r = int(radius)
    if r < 1:
        return gather_ddcl_mert_pooled_windows(
            song_audio, times, radius=r, hop_sec=hop_sec
        )

    n_frames = int(song_audio.shape[0])
    center_idx = np.rint(times / float(hop_sec)).astype(np.int64)
    oob = (center_idx - r < 0) | (center_idx + r >= n_frames)
    pooled = (
        np.stack([pre, post], axis=1)
        .reshape(n_steps, 2, *tail_shape)
        .astype(out_dtype, copy=False)
    )
    if np.any(oob):
        pooled[oob] = gather_ddcl_mert_pooled_windows(
            song_audio, times[oob], radius=r, hop_sec=hop_sec
        )
    return pooled


def corrupt_step_audio(
    step_audio: np.ndarray,
    mode: str,
    *,
    seed: int = 0,
) -> np.ndarray:
    """Apply Stage-2 audio-grounding corruption to per-step audio tensors.

    Args:
        step_audio: Per-step audio tensor ``(N, win_len, ...)``.
        mode: One of ``"none"``, ``"shuffle"``, or ``"zeros"``.
        seed: Deterministic RNG seed for ``"shuffle"``.

    Returns:
        Corrupted float array preserving ``step_audio`` floating dtype.

    Raises:
        ValueError: If ``mode`` is not in ``VALID_GROUNDING_MODES``.
    """
    mode_norm = str(mode).strip().lower()
    if mode_norm not in constants.VALID_GROUNDING_MODES:
        raise ValueError(
            f"corruption mode must be in {constants.VALID_GROUNDING_MODES}, "
            f"got {mode!r}"
        )
    if mode_norm == constants.GROUNDING_NONE:
        return step_audio
    if mode_norm == constants.GROUNDING_ZEROS:
        return np.zeros_like(step_audio)
    n_steps = int(step_audio.shape[0])
    if n_steps <= 1:
        return step_audio.copy()
    rng = np.random.default_rng(int(seed))
    perm = rng.permutation(n_steps)
    return step_audio[perm].copy()
