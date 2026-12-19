"""Whole-song bar-level structural conditioning sidecars (``STRUCT_BAR_DIM=14``).

Computes ``(n_beats, 14)`` ``float16`` ``*.struct_bar.npy`` tensors purely from
``.muq.npy`` + ``.stems48_44k.npy`` (never ``.mert.npy``, absent on ``multigenre``):
6 self-similarity dims, 4 energy contour dims, and 4 stem-dominance simplex dims.
"""

from __future__ import annotations

import math
import os
import pathlib

import numpy as np

STRUCT_BAR_DIM = 14
STRUCT_BAR_CACHE_SUFFIX = ".struct_bar.npy"
STRUCT_BAR_BEATS_PER_BAR = 4
STRUCT_MUQ_CACHE_SUFFIX = ".muq.npy"
STRUCT_MUQ_FPS = 100.0
STRUCT_STEMS_CACHE_SUFFIX = ".stems48_44k.npy"
STRUCT_STEM_LOG_RMS_CHANNELS: tuple[int, ...] = (0, 6, 12, 18)
STRUCT_FEATURE_NAMES: tuple[str, ...] = (
    "sim_max",
    "sim_mean_topk4",
    "novelty_checker",
    "sim_lag_4bar",
    "sim_lag_8bar",
    "section_progress_since_novelty",
    "energy_z",
    "energy_delta_1bar",
    "energy_delta_4bar",
    "energy_pctile",
    "stem_frac_drums",
    "stem_frac_bass",
    "stem_frac_other",
    "stem_frac_vocals",
)

_EPS = 1e-8
_MAX_LOG_RMS_CLIP = 20.0
_MIN_LAG_BARS = 2
_CHECKERBOARD_HALF_WIDTH = 4
_TOP_K_MATCHES = 4
_PROGRESS_NORM_BARS = 16.0
_ENERGY_Z_SCALE = 3.0


def _bar_count(n_beats: int, beats_per_bar: int = STRUCT_BAR_BEATS_PER_BAR) -> int:
    """Return number of bars covering ``n_beats`` beats."""
    if n_beats <= 0:
        return 0
    return int(math.ceil(float(n_beats) / float(beats_per_bar)))


def _foote_checkerboard_kernel(half_width: int) -> np.ndarray:
    """Build a zero-mean L1-normalized Gaussian-tapered Foote checkerboard kernel."""
    k = int(half_width)
    if k < 1:
        raise ValueError(f"half_width must be >= 1, got {half_width}")
    coords = np.arange(-k, k, dtype=np.float32) + 0.5
    g1d = np.exp(-0.5 * (coords / max(float(k) * 0.5, 1.0)) ** 2)
    kernel = (np.outer(g1d, g1d) * np.sign(np.outer(coords, coords))).astype(np.float32)
    pos_sum = float(np.sum(np.abs(kernel)))
    return kernel / (pos_sum * 0.5) if pos_sum > _EPS else kernel


def _compute_checkerboard_novelty(
    sim_matrix: np.ndarray,
    *,
    half_width: int = _CHECKERBOARD_HALF_WIDTH,
    causal: bool = False,
) -> np.ndarray:
    """Compute bounded Foote checkerboard novelty in ``[-1, 1]`` along the diagonal."""
    n_bars = int(sim_matrix.shape[0])
    novelty = np.zeros(n_bars, dtype=np.float32)
    if n_bars < 2:
        return novelty
    k = int(half_width)
    kernel = _foote_checkerboard_kernel(k)
    size = 2 * k
    if causal:
        # Causal mode evaluates contrast strictly inside [m - 2k + 1, m].
        for m in range(n_bars):
            lo = m - size + 1
            hi = m + 1
            src_lo = max(0, lo)
            pad_lo = src_lo - lo
            patch = np.zeros((size, size), dtype=np.float32)
            sub = sim_matrix[src_lo:hi, src_lo:hi]
            h = sub.shape[0]
            patch[pad_lo : pad_lo + h, pad_lo : pad_lo + h] = sub
            novelty[m] = float(np.sum(patch * kernel))
    else:
        padded = np.pad(sim_matrix, ((k, k), (k, k)), mode="edge")
        for m in range(n_bars):
            patch = padded[m : m + size, m : m + size]
            novelty[m] = float(np.sum(patch * kernel))
    return np.clip(novelty, -1.0, 1.0)


def _compute_section_progress(
    novelty: np.ndarray,
    *,
    progress_norm_bars: float = _PROGRESS_NORM_BARS,
) -> np.ndarray:
    """Return normalized bars elapsed since the last local novelty peak in ``[0, 1]``."""
    n_bars = int(novelty.shape[0])
    progress = np.zeros(n_bars, dtype=np.float32)
    if n_bars == 0:
        return progress
    med = float(np.median(novelty))
    std = float(np.std(novelty))
    thresh = med + 0.5 * std
    last_peak = 0
    for m in range(n_bars):
        if m > 0:
            left = float(novelty[m - 1])
            right = float(novelty[m + 1]) if m + 1 < n_bars else -math.inf
            cur = float(novelty[m])
            if cur >= left and cur >= right and cur > thresh:
                last_peak = m
        progress[m] = float(m - last_peak) / float(max(progress_norm_bars, 1.0))
    return np.clip(progress, 0.0, 1.0)


def pool_frames_to_bars(
    frames: np.ndarray,
    beat_times_sec: np.ndarray,
    *,
    fps: float = STRUCT_MUQ_FPS,
    beats_per_bar: int = STRUCT_BAR_BEATS_PER_BAR,
) -> np.ndarray:
    """Pool frame-level SSL embeddings into L2-normalized bar embeddings."""
    if fps <= 0.0:
        raise ValueError(f"fps must be positive, got {fps}")
    if beats_per_bar < 1:
        raise ValueError(f"beats_per_bar must be >= 1, got {beats_per_bar}")
    arr = np.asarray(frames, dtype=np.float32)
    if arr.ndim == 3:
        arr = arr.mean(axis=1)
    if arr.ndim != 2:
        raise ValueError(f"Expected 2D or 3D frames array, got shape {arr.shape}")
    times = np.asarray(beat_times_sec, dtype=np.float64).reshape(-1)
    n_beats = int(times.shape[0])
    n_bars = _bar_count(n_beats, beats_per_bar)
    dim = int(arr.shape[1])
    if n_bars == 0 or dim == 0 or int(arr.shape[0]) == 0:
        return np.zeros((n_bars, dim), dtype=np.float32)
    n_frames = int(arr.shape[0])
    step_sec = float(np.median(np.diff(times))) if n_beats >= 2 else 0.5
    if not np.isfinite(step_sec) or step_sec <= 0.0:
        step_sec = 0.5

    bar_embs = np.zeros((n_bars, dim), dtype=np.float32)
    for m in range(n_bars):
        b0 = m * beats_per_bar
        b1 = min(b0 + beats_per_bar, n_beats)
        t_start = float(times[b0])
        if b1 < n_beats:
            t_end = float(times[b1])
        else:
            t_end = float(times[b1 - 1]) + step_sec * float(max(b1 - b0, 1))
        i0 = int(np.clip(round(t_start * fps), 0, n_frames - 1))
        i1 = int(np.clip(round(t_end * fps), i0 + 1, n_frames))
        emb = arr[i0:i1].mean(axis=0)
        norm = float(np.linalg.norm(emb))
        if np.isfinite(norm) and norm > _EPS:
            bar_embs[m] = emb / norm
    return np.nan_to_num(bar_embs, nan=0.0, posinf=0.0, neginf=0.0)


def compute_bar_self_similarity_features(
    bar_embs: np.ndarray,
    *,
    causal: bool = False,
    min_lag: int = _MIN_LAG_BARS,
    checkerboard_half_width: int = _CHECKERBOARD_HALF_WIDTH,
    top_k: int = _TOP_K_MATCHES,
    progress_norm_bars: float = _PROGRESS_NORM_BARS,
) -> np.ndarray:
    """Compute 6-dim bar self-similarity summary via a single 2D GEMM ``E @ E.T``."""
    embs = np.asarray(bar_embs, dtype=np.float32)
    if embs.ndim != 2:
        raise ValueError(f"bar_embs must be 2D, got shape {embs.shape}")
    if min_lag < 1:
        raise ValueError(f"min_lag must be >= 1, got {min_lag}")
    if top_k < 1:
        raise ValueError(f"top_k must be >= 1, got {top_k}")
    n_bars = int(embs.shape[0])
    out = np.zeros((n_bars, 6), dtype=np.float32)
    if n_bars == 0:
        return out

    norms = np.linalg.norm(embs, axis=1, keepdims=True)
    safe_norms = np.where(norms > _EPS, norms, 1.0)
    unit = np.where(norms > _EPS, embs / safe_norms, 0.0)
    sim = np.clip(unit @ unit.T, -1.0, 1.0)
    sim = np.nan_to_num(sim, nan=0.0, posinf=1.0, neginf=-1.0)

    idx = np.arange(n_bars)
    if causal:
        valid_mask = idx[np.newaxis, :] <= (idx[:, np.newaxis] - min_lag)
    else:
        valid_mask = np.abs(idx[:, np.newaxis] - idx[np.newaxis, :]) >= min_lag

    masked_sim = np.where(valid_mask, sim, -np.inf)
    for m in range(n_bars):
        row_valid = valid_mask[m]
        if np.any(row_valid):
            vals = masked_sim[m, row_valid]
            out[m, 0] = float(np.max(vals))
            if vals.size <= top_k:
                out[m, 1] = float(np.mean(vals))
            else:
                part = np.partition(vals, -top_k)[-top_k:]
                out[m, 1] = float(np.mean(part))
        if m >= 4:
            out[m, 3] = float(sim[m, m - 4])
        if m >= 8:
            out[m, 4] = float(sim[m, m - 8])

    novelty = _compute_checkerboard_novelty(
        sim, half_width=checkerboard_half_width, causal=causal
    )
    out[:, 2] = novelty
    out[:, 5] = _compute_section_progress(
        novelty, progress_norm_bars=progress_norm_bars
    )
    return np.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0)


def compute_bar_energy_and_stem_features(
    stems48: np.ndarray,
    *,
    n_beats: int | None = None,
    beats_per_bar: int = STRUCT_BAR_BEATS_PER_BAR,
    causal: bool = False,
) -> np.ndarray:
    """Compute 4-dim energy contour + 4-dim stem-dominance simplex from stems ``log_rms``."""
    arr = np.asarray(stems48, dtype=np.float32)
    if arr.ndim != 3 or arr.shape[2] < max(STRUCT_STEM_LOG_RMS_CHANNELS) + 1:
        raise ValueError(
            f"stems48 must have shape (n_beats, n_slots, >=19), got {arr.shape}"
        )
    if beats_per_bar < 1:
        raise ValueError(f"beats_per_bar must be >= 1, got {beats_per_bar}")
    src_beats = int(arr.shape[0])
    target_beats = src_beats if n_beats is None else int(n_beats)
    n_bars = _bar_count(target_beats, beats_per_bar)
    out = np.zeros((n_bars, 8), dtype=np.float32)
    if n_bars == 0 or src_beats == 0:
        return out

    log_rms = np.nan_to_num(
        arr[:, :, list(STRUCT_STEM_LOG_RMS_CHANNELS)],
        nan=0.0,
        posinf=_MAX_LOG_RMS_CLIP,
        neginf=0.0,
    )
    log_rms = np.clip(log_rms, 0.0, _MAX_LOG_RMS_CLIP)
    # Recover linear RMS energy proxy from log1p(rms / med_mix_rms).
    stem_power = np.square(np.expm1(log_rms))
    beat_stem_energy = stem_power.mean(axis=1)  # (src_beats, 4)

    bar_stem_energy = np.zeros((n_bars, 4), dtype=np.float32)
    for m in range(n_bars):
        b0 = m * beats_per_bar
        b1 = min(b0 + beats_per_bar, src_beats)
        if b0 < b1:
            bar_stem_energy[m] = beat_stem_energy[b0:b1].mean(axis=0)
        elif src_beats > 0:
            bar_stem_energy[m] = beat_stem_energy[src_beats - 1]

    bar_total = bar_stem_energy.sum(axis=1)  # (n_bars,)
    log_e = np.log(bar_total + _EPS)
    if causal:
        energy_z = np.zeros(n_bars, dtype=np.float32)
        for m in range(n_bars):
            prefix = log_e[: m + 1]
            std = float(np.std(prefix))
            if std > _EPS:
                energy_z[m] = float(
                    np.clip(
                        (log_e[m] - float(np.mean(prefix))) / (_ENERGY_Z_SCALE * std),
                        -1.0,
                        1.0,
                    )
                )
    else:
        std = float(np.std(log_e))
        if std > _EPS:
            energy_z = np.clip(
                (log_e - float(np.mean(log_e))) / (_ENERGY_Z_SCALE * std), -1.0, 1.0
            ).astype(np.float32)
        else:
            energy_z = np.zeros(n_bars, dtype=np.float32)

    out[:, 0] = energy_z
    for m in range(1, n_bars):
        out[m, 1] = float(np.clip(energy_z[m] - energy_z[m - 1], -1.0, 1.0))
        prev4 = float(np.mean(energy_z[max(0, m - 4) : m]))
        out[m, 2] = float(np.clip(energy_z[m] - prev4, -1.0, 1.0))

    if float(np.max(bar_total)) <= _EPS:
        out[:, 3] = 0.0
    elif causal:
        out[0, 3] = 0.5
        for m in range(1, n_bars):
            prefix = bar_total[: m + 1]
            avg_rank = float(np.sum(prefix < bar_total[m])) + 0.5 * float(
                np.sum(prefix == bar_total[m]) - 1
            )
            out[m, 3] = float(np.clip(avg_rank / float(m), 0.0, 1.0))
    elif n_bars == 1:
        out[0, 3] = 0.5
    else:
        # Average rank percentile handles flat ties cleanly without arbitrary order.
        order = np.argsort(bar_total, kind="mergesort")
        vals = bar_total[order]
        starts = np.flatnonzero(np.concatenate(([True], vals[1:] != vals[:-1])))
        ends = np.concatenate((starts[1:], [n_bars]))
        ranks = np.empty(n_bars, dtype=np.float32)
        for s_i, e_i in zip(starts, ends, strict=True):
            ranks[order[s_i:e_i]] = 0.5 * float(s_i + e_i - 1)
        out[:, 3] = np.clip(ranks / float(n_bars - 1), 0.0, 1.0)

    denom = bar_total[:, np.newaxis]
    has_energy = denom > _EPS
    stem_fracs = np.where(
        has_energy, bar_stem_energy / np.where(has_energy, denom, 1.0), 0.0
    )
    out[:, 4:8] = np.clip(stem_fracs, 0.0, 1.0)
    return np.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0)


def compute_bar_structure_features(
    muq_frames: np.ndarray,
    stems48: np.ndarray,
    beat_times_sec: np.ndarray,
    *,
    muq_fps: float = STRUCT_MUQ_FPS,
    beats_per_bar: int = STRUCT_BAR_BEATS_PER_BAR,
    causal: bool = False,
) -> np.ndarray:
    """Compute ``(n_bars, 14)`` float32 whole-song structural features."""
    times = np.asarray(beat_times_sec, dtype=np.float64).reshape(-1)
    n_beats = int(times.shape[0])
    if n_beats == 0:
        return np.zeros((0, STRUCT_BAR_DIM), dtype=np.float32)
    bar_embs = pool_frames_to_bars(
        muq_frames, times, fps=muq_fps, beats_per_bar=beats_per_bar
    )
    ssm = compute_bar_self_similarity_features(bar_embs, causal=causal)
    energy_stems = compute_bar_energy_and_stem_features(
        stems48, n_beats=n_beats, beats_per_bar=beats_per_bar, causal=causal
    )
    out = np.concatenate([ssm, energy_stems], axis=1).astype(np.float32, copy=False)
    return np.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0)


def broadcast_bar_to_beats(
    bar_feats: np.ndarray,
    n_beats: int,
    *,
    beats_per_bar: int = STRUCT_BAR_BEATS_PER_BAR,
) -> np.ndarray:
    """Broadcast ``(n_bars, 14)`` bar features to ``(n_beats, 14)`` beat alignment."""
    arr = np.asarray(bar_feats)
    if arr.ndim != 2 or arr.shape[1] != STRUCT_BAR_DIM:
        raise ValueError(
            f"bar_feats must have shape (n_bars, {STRUCT_BAR_DIM}), got {arr.shape}"
        )
    if beats_per_bar < 1:
        raise ValueError(f"beats_per_bar must be >= 1, got {beats_per_bar}")
    target = int(n_beats)
    if target <= 0:
        return np.zeros((0, STRUCT_BAR_DIM), dtype=arr.dtype)
    if arr.shape[0] == 0:
        return np.zeros((target, STRUCT_BAR_DIM), dtype=arr.dtype)
    bar_idx = np.clip(
        np.arange(target, dtype=np.int64) // int(beats_per_bar),
        0,
        int(arr.shape[0]) - 1,
    )
    return np.ascontiguousarray(arr[bar_idx])


def compute_song_struct_bar_features(
    muq_frames: np.ndarray,
    stems48: np.ndarray,
    beat_times_sec: np.ndarray,
    *,
    muq_fps: float = STRUCT_MUQ_FPS,
    beats_per_bar: int = STRUCT_BAR_BEATS_PER_BAR,
    causal: bool = False,
    dtype: np.dtype | type[np.floating] = np.float16,
) -> np.ndarray:
    """Compute beat-aligned ``(n_beats, 14)`` structural conditioning sidecar."""
    bar_feats = compute_bar_structure_features(
        muq_frames,
        stems48,
        beat_times_sec,
        muq_fps=muq_fps,
        beats_per_bar=beats_per_bar,
        causal=causal,
    )
    beat_feats = broadcast_bar_to_beats(
        bar_feats,
        int(np.asarray(beat_times_sec).reshape(-1).shape[0]),
        beats_per_bar=beats_per_bar,
    )
    return np.ascontiguousarray(beat_feats.astype(dtype, copy=False))


def extract_song_struct_bar_sidecar(
    audio_path: str | os.PathLike[str],
    beat_times_sec: np.ndarray,
    *,
    muq_suffix: str = STRUCT_MUQ_CACHE_SUFFIX,
    stems_suffix: str = STRUCT_STEMS_CACHE_SUFFIX,
    muq_fps: float = STRUCT_MUQ_FPS,
    beats_per_bar: int = STRUCT_BAR_BEATS_PER_BAR,
    causal: bool = False,
) -> np.ndarray:
    """Load ``.muq.npy`` + ``.stems48_44k.npy`` sidecars and compute ``(n_beats, 14)``.

    Args:
        audio_path: Song audio path used to locate sibling sidecar files.
        beat_times_sec: Beat onset timestamps in seconds ``(n_beats,)``.
        muq_suffix: Sibling MuQ SSL suffix (default ``.muq.npy``; ``.mert.npy`` forbidden).
        stems_suffix: Sibling HDemucs stems suffix (default ``.stems48_44k.npy``).
        muq_fps: Frame rate of ``muq_suffix`` in Hz (default ``100.0``).
        beats_per_bar: Beats per bar (default ``4``).
        causal: Whether to compute causal self-similarity and energy percentiles.

    Returns:
        Contiguous float16 array of shape ``(n_beats, 14)``.

    Raises:
        ValueError: If ``muq_suffix`` references ``mert``.
        FileNotFoundError: If either required sibling sidecar file is missing.
    """
    if "mert" in muq_suffix.lower():
        raise ValueError(
            f"struct_bar must use .muq.npy (not MERT, absent on multigenre); got {muq_suffix!r}"
        )
    base = pathlib.Path(audio_path)
    muq_path = base.with_suffix(muq_suffix)
    stems_path = base.with_suffix(stems_suffix)
    if not muq_path.is_file():
        raise FileNotFoundError(f"Missing MuQ sidecar file: {muq_path}")
    if not stems_path.is_file():
        raise FileNotFoundError(f"Missing stems48 sidecar file: {stems_path}")
    # Sequential read avoids random 4 KiB page-fault storms on DrvFs/FUSE/NFS.
    muq_arr = np.load(muq_path, allow_pickle=False)
    stems_arr = np.load(stems_path, allow_pickle=False)
    return compute_song_struct_bar_features(
        muq_arr,
        stems_arr,
        beat_times_sec,
        muq_fps=muq_fps,
        beats_per_bar=beats_per_bar,
        causal=causal,
        dtype=np.float16,
    )


def load_struct_bar_features(
    audio_path: str | os.PathLike[str],
    *,
    cache_suffix: str = STRUCT_BAR_CACHE_SUFFIX,
) -> np.ndarray:
    """Load and validate a precomputed ``*.struct_bar.npy`` sidecar array.

    Args:
        audio_path: Song audio path used to resolve sibling sidecar filename.
        cache_suffix: Sibling ``.npy`` suffix (default ``.struct_bar.npy``).

    Returns:
        Loaded array of shape ``(n_beats, 14)``.

    Raises:
        FileNotFoundError: If the sidecar file does not exist.
        ValueError: If the loaded array does not have shape ``(n_beats, 14)``.
    """
    sidecar_path = pathlib.Path(audio_path).with_suffix(cache_suffix)
    if not sidecar_path.is_file():
        raise FileNotFoundError(
            f"struct_bar sidecar file not found: {sidecar_path} "
            "(run scripts/extract_struct_bar_features.py first)"
        )
    arr = np.load(sidecar_path, allow_pickle=False)
    if arr.ndim != 2 or arr.shape[1] != STRUCT_BAR_DIM:
        raise ValueError(
            f"struct_bar sidecar {sidecar_path} expected shape "
            f"(n_beats, {STRUCT_BAR_DIM}), got {arr.shape}"
        )
    return arr


def slice_or_pad_struct_bar(arr: np.ndarray, n_beats: int) -> np.ndarray:
    """Slice or zero-pad a ``(T, 14)`` structural array to exactly ``n_beats`` rows.

    Args:
        arr: Structural sidecar array of shape ``(T, 14)``.
        n_beats: Target beat length.

    Returns:
        Contiguous array of shape ``(n_beats, 14)`` preserving ``arr.dtype``.

    Raises:
        ValueError: If ``arr`` does not have shape ``(T, 14)``.
    """
    if arr.ndim != 2 or arr.shape[1] != STRUCT_BAR_DIM:
        raise ValueError(
            f"struct_bar array expected shape (T, {STRUCT_BAR_DIM}), got {arr.shape}"
        )
    target = int(n_beats)
    if target <= 0:
        return np.zeros((0, STRUCT_BAR_DIM), dtype=arr.dtype)
    if arr.shape[0] >= target:
        return np.ascontiguousarray(arr[:target])
    out = np.zeros((target, STRUCT_BAR_DIM), dtype=arr.dtype)
    if arr.shape[0] > 0:
        out[: arr.shape[0]] = arr
    return out


__all__ = [
    "STRUCT_BAR_BEATS_PER_BAR",
    "STRUCT_BAR_CACHE_SUFFIX",
    "STRUCT_BAR_DIM",
    "STRUCT_FEATURE_NAMES",
    "STRUCT_MUQ_CACHE_SUFFIX",
    "STRUCT_MUQ_FPS",
    "STRUCT_STEMS_CACHE_SUFFIX",
    "STRUCT_STEM_LOG_RMS_CHANNELS",
    "broadcast_bar_to_beats",
    "compute_bar_energy_and_stem_features",
    "compute_bar_self_similarity_features",
    "compute_bar_structure_features",
    "compute_song_struct_bar_features",
    "extract_song_struct_bar_sidecar",
    "load_struct_bar_features",
    "pool_frames_to_bars",
    "slice_or_pad_struct_bar",
]
