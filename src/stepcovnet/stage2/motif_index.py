"""Causal phrase-MERT motif index search and candidate pool selection."""

from __future__ import annotations

import dataclasses

import numpy as np

from stepcovnet.ssl import fp16_ops
from stepcovnet.stage2 import constants, motif_audio

DEFAULT_MOTIF_MIN_LAG_BEATS = 4.0
DEFAULT_MOTIF_MIN_SIM = 0.75
DEFAULT_MOTIF_TOP_K = constants.DEFAULT_MOTIF_TOP_K
DEFAULT_MOTIF_V3_TOP_K = constants.DEFAULT_MOTIF_V3_TOP_K
DEFAULT_MOTIF_FALLBACK_MIN_LAG_BEATS = 2.0
DEFAULT_MOTIF_FALLBACK_MIN_SIM = 0.80
_MOTIF_PHASE_TOL = 0.05
_MOTIF_RHYTHM_TOL = 0.10
_MOTIF_BEAT_OFFSETS = (-2.0, -1.0, 0.0, 1.0, 2.0)


@dataclasses.dataclass(frozen=True)
class CausalMotifIndex:
    """Audio-and-rhythm-only causal motif pointers for one chart.

    Depends strictly on song audio and placed beat timings (never arrow labels),
    so it is mirror-invariant and shared identically across teacher-forced
    training, evaluation, and autoregressive free-run generation.

    Attributes:
        match_idx: Best strictly earlier step index ``t' < t`` per step, shape
            ``(N,)`` int64 (``-1`` when no valid causal match passes threshold).
        match_sim: Phrase cosine similarity ``sim(t, t')`` in ``[0, 1]``, shape
            ``(N,)`` float32 (``0.0`` when ``match_idx == -1``).
        match_beat_lag: Beat distance ``beats[t] - beats[t']``, shape ``(N,)``
            float32 (``0.0`` when ``match_idx == -1``).
        cand_idx: Optional top-``K`` causal candidate indices ``(N, K)`` int64
            sorted descending by phrase similarity (``-1`` for missing slots).
        cand_sim: Optional top-``K`` similarities ``(N, K)`` float32.
        cand_beat_lag: Optional top-``K`` beat lags ``(N, K)`` float32.
    """

    match_idx: np.ndarray
    match_sim: np.ndarray
    match_beat_lag: np.ndarray
    cand_idx: np.ndarray | None = None
    cand_sim: np.ndarray | None = None
    cand_beat_lag: np.ndarray | None = None


def _select_top_k_masked(
    sim_mat: np.ndarray,
    valid_mask: np.ndarray,
    *,
    min_sim: float,
    top_k: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Select top-``top_k`` valid columns per row in descending similarity order.

    Uses repeated ``np.argmax`` over masked rows so rank ``0`` matches single-best
    tie-breaking identically (lowest index breaks exact ties).

    Args:
        sim_mat: Pairwise similarity matrix ``(N, N)`` float32.
        valid_mask: Boolean eligibility mask ``(N, N)``.
        min_sim: Minimum similarity threshold to accept a candidate.
        top_k: Number of top candidates to extract per row.

    Returns:
        Tuple ``(cand_idx, cand_sim)`` shaped ``(N, top_k)`` with ``-1`` / ``0.0``
        for unavailable slots.
    """
    n_steps = int(sim_mat.shape[0])
    k_cap = max(1, int(top_k))
    cand_idx = np.full((n_steps, k_cap), -1, dtype=np.int64)
    cand_sim = np.zeros((n_steps, k_cap), dtype=np.float32)
    if n_steps == 0:
        return cand_idx, cand_sim

    idx = np.arange(n_steps, dtype=np.int64)
    work = np.where(valid_mask, sim_mat, np.float32(-2.0))
    thresh = float(min_sim)
    for k in range(k_cap):
        best_j = np.argmax(work, axis=1)
        best_s = work[idx, best_j]
        ok = best_s >= thresh
        if not np.any(ok):
            break
        cand_idx[ok, k] = best_j[ok]
        cand_sim[ok, k] = np.clip(best_s[ok], 0.0, 1.0)
        work[ok, best_j[ok]] = np.float32(-2.0)
    return cand_idx, cand_sim


def compute_song_motif_embeddings(
    song_audio: np.ndarray,
) -> np.ndarray:
    """Precompute unit-normalized 11-frame boxcar phrase embeddings for every frame.

    Uses contiguous float32 slice accumulation (zero ``(U, 11, D)`` fancy-index
    temporary allocation) so multi-difficulty charts of the same song share one
    exact ``(F, D_flat)`` lookup table.

    Args:
        song_audio: 100 Hz feature array shaped ``(F, D)`` or ``(F, L, D)``.

    Returns:
        Float32 array shaped ``(F, D_flat)`` with L2-normalized 11-frame means.
    """
    n_frames = int(song_audio.shape[0])
    if n_frames == 0:
        feat_dim = int(np.prod(song_audio.shape[1:])) if song_audio.ndim > 1 else 1
        return np.zeros((0, feat_dim), dtype=np.float32)
    pad_half = 5
    if song_audio.dtype == np.float16:
        return fp16_ops.fast_fp16_boxcar_unit_embs(song_audio, pad_half=pad_half)
    win_len = 2 * pad_half + 1
    f32 = np.asarray(song_audio, dtype=np.float32)
    padded = np.empty((n_frames + 2 * pad_half, *f32.shape[1:]), dtype=np.float32)
    padded[:pad_half] = f32[0]
    padded[pad_half : pad_half + n_frames] = f32
    padded[pad_half + n_frames :] = f32[-1]
    win_mean = np.zeros_like(f32)
    for off in range(win_len):
        win_mean += padded[off : off + n_frames]
    win_mean *= np.float32(1.0 / float(win_len))
    if win_mean.ndim == 3:
        win_mean = motif_audio._l2_normalize_rows(win_mean).reshape(n_frames, -1)
    return motif_audio._l2_normalize_rows(win_mean)


def compute_causal_motif_index(
    song_audio: np.ndarray | None,
    times_sec: np.ndarray,
    beats: np.ndarray,
    beat_phase: np.ndarray,
    delta_beat_prev: np.ndarray,
    delta_beat_next: np.ndarray,
    bpm: float,
    *,
    min_lag_beats: float = DEFAULT_MOTIF_MIN_LAG_BEATS,
    min_sim: float = DEFAULT_MOTIF_MIN_SIM,
    top_k: int = 1,
    fallback_min_lag_beats: float | None = None,
    fallback_min_sim: float = DEFAULT_MOTIF_FALLBACK_MIN_SIM,
    hop_sec: float = constants.MEL_HOP_SEC,
    audio_corruption: str = constants.GROUNDING_NONE,
    corruption_seed: int = 0,
    precomputed_win_embs: np.ndarray | None = None,
) -> CausalMotifIndex:
    """Find best strictly earlier phrase-MERT + rhythm-matched step(s) ``t' < t``.

    Args:
        song_audio: 100 Hz MERT feature array ``(F, D)`` or ``(F, L, D)``, or
            ``None``.
        times_sec: Step timestamps in seconds, shape ``(N,)``.
        beats: Step beat positions, shape ``(N,)``.
        beat_phase: Fractional beat positions ``beats % 1.0``, shape ``(N,)``.
        delta_beat_prev: Beat gap from previous step, shape ``(N,)``.
        delta_beat_next: Beat gap to next step, shape ``(N,)``.
        bpm: Initial chart BPM for ``+-2``-beat phrase sampling.
        min_lag_beats: Minimum causal lag in beats (default ``4.0``).
        min_sim: Minimum phrase cosine similarity to accept a match (default ``0.75``).
        top_k: Number of top causal candidates to retain per step (default ``1``;
            set ``>= 5`` for Motif v2 multi-candidate reranking).
        fallback_min_lag_beats: Optional shorter causal lag floor (e.g. ``2.0``
            beats) queried ONLY for steps with zero matches at ``min_lag_beats``.
        fallback_min_sim: Similarity threshold for fallback matches (default ``0.80``).
        hop_sec: Frame hop in seconds (default ``0.01`` = 100 Hz).
        audio_corruption: ``"none"``, ``"shuffle"``, or ``"zeros"``.
        corruption_seed: Deterministic RNG seed when ``audio_corruption="shuffle"``.

    Returns:
        :class:`CausalMotifIndex` with length ``N`` arrays (and optional ``(N, K)``
        candidate tables when ``top_k > 1``).

    Raises:
        ValueError: If ``audio_corruption`` or ``top_k`` is invalid.
    """
    mode = str(audio_corruption).strip().lower()
    if mode not in constants.VALID_GROUNDING_MODES:
        raise ValueError(
            f"audio_corruption must be in {constants.VALID_GROUNDING_MODES}, "
            f"got {audio_corruption!r}"
        )
    k_cap = int(top_k)
    if k_cap < 1:
        raise ValueError(f"top_k must be >= 1, got {top_k}")

    times = np.asarray(times_sec, dtype=np.float64).reshape(-1)
    n_steps = int(times.shape[0])
    empty_cand_idx = (
        np.full((n_steps, k_cap), -1, dtype=np.int64) if k_cap > 1 else None
    )
    empty_cand_sim = np.zeros((n_steps, k_cap), dtype=np.float32) if k_cap > 1 else None
    empty_cand_lag = np.zeros((n_steps, k_cap), dtype=np.float32) if k_cap > 1 else None
    empty = CausalMotifIndex(
        match_idx=np.full((n_steps,), -1, dtype=np.int64),
        match_sim=np.zeros((n_steps,), dtype=np.float32),
        match_beat_lag=np.zeros((n_steps,), dtype=np.float32),
        cand_idx=empty_cand_idx,
        cand_sim=empty_cand_sim,
        cand_beat_lag=empty_cand_lag,
    )
    if (
        n_steps <= 1
        or song_audio is None
        or song_audio.shape[0] == 0
        or mode == constants.GROUNDING_ZEROS
    ):
        return empty

    n_frames = int(song_audio.shape[0])
    sec_per_beat = 60.0 / max(float(bpm), 1.0)
    win_offs = np.arange(-5, 6, dtype=np.int64)

    perm: np.ndarray | None = None
    if mode == constants.GROUNDING_SHUFFLE:
        perm = np.random.default_rng(int(corruption_seed)).permutation(n_steps)

    beat_secs = np.asarray(_MOTIF_BEAT_OFFSETS, dtype=np.float64) * sec_per_beat
    centers = np.clip(
        np.rint(
            (times[np.newaxis, :] + beat_secs[:, np.newaxis]) / float(hop_sec)
        ).astype(np.int64),
        0,
        n_frames - 1,
    )
    if (
        precomputed_win_embs is not None
        and int(precomputed_win_embs.shape[0]) == n_frames
    ):
        embs = precomputed_win_embs[centers]
    else:
        # Deduplicate centers and accumulate 11 offsets in-place (avoids (U,11,D) temp).
        u_centers, inv_c = np.unique(centers, return_inverse=True)
        u_acc = np.zeros(
            (int(u_centers.shape[0]), *song_audio.shape[1:]), dtype=np.float32
        )
        for off in win_offs:
            u_acc += song_audio[np.clip(u_centers + off, 0, n_frames - 1)]
        u_acc *= np.float32(1.0 / float(len(win_offs)))
        if u_acc.ndim == 3:
            u_acc = motif_audio._l2_normalize_rows(u_acc).reshape(
                int(u_centers.shape[0]), -1
            )
        u_emb = motif_audio._l2_normalize_rows(u_acc)
        embs = u_emb[inv_c].reshape(len(_MOTIF_BEAT_OFFSETS), n_steps, -1)
    stacked = np.transpose(embs, (1, 0, 2)).reshape(n_steps, -1)
    if perm is not None:
        stacked = stacked[perm]
    sim_mat = (stacked @ stacked.T) / float(len(_MOTIF_BEAT_OFFSETS))

    beats_arr = np.asarray(beats, dtype=np.float64).reshape(-1)
    bp = np.asarray(beat_phase, dtype=np.float32).reshape(-1)
    dp = np.asarray(delta_beat_prev, dtype=np.float32).reshape(-1)
    dn = np.asarray(delta_beat_next, dtype=np.float32).reshape(-1)

    idx = np.arange(n_steps, dtype=np.int64)
    beat_diff = beats_arr[:, np.newaxis] - beats_arr[np.newaxis, :]
    rhythm_ok = (
        (idx[np.newaxis, :] < idx[:, np.newaxis])
        & (
            motif_audio._circular_phase_diff(bp[:, np.newaxis], bp[np.newaxis, :])
            <= _MOTIF_PHASE_TOL
        )
        & (np.abs(dp[:, np.newaxis] - dp[np.newaxis, :]) <= _MOTIF_RHYTHM_TOL)
        & (np.abs(dn[:, np.newaxis] - dn[np.newaxis, :]) <= _MOTIF_RHYTHM_TOL)
    )
    primary_valid = rhythm_ok & (beat_diff >= float(min_lag_beats))

    cand_idx, cand_sim = _select_top_k_masked(
        sim_mat, primary_valid, min_sim=float(min_sim), top_k=k_cap
    )

    if fallback_min_lag_beats is not None and 0.0 < float(
        fallback_min_lag_beats
    ) < float(min_lag_beats):
        no_primary = cand_idx[:, 0] < 0
        fb_valid = (
            no_primary[:, np.newaxis]
            & rhythm_ok
            & (beat_diff >= float(fallback_min_lag_beats))
            & (beat_diff < float(min_lag_beats))
        )
        fb_thresh = max(float(min_sim), float(fallback_min_sim))
        fb_idx, fb_sim = _select_top_k_masked(
            sim_mat, fb_valid, min_sim=fb_thresh, top_k=k_cap
        )
        cand_idx[no_primary] = fb_idx[no_primary]
        cand_sim[no_primary] = fb_sim[no_primary]

    safe_cand = np.maximum(cand_idx, 0)
    raw_cand_lag = np.maximum(beats_arr[:, np.newaxis] - beats_arr[safe_cand], 0.0)
    cand_beat_lag = np.where(cand_idx >= 0, raw_cand_lag, 0.0).astype(np.float32)

    match_idx = cand_idx[:, 0].copy()
    match_sim = cand_sim[:, 0].copy()
    match_beat_lag = cand_beat_lag[:, 0].copy()
    if k_cap > 1:
        return CausalMotifIndex(
            match_idx=match_idx,
            match_sim=match_sim,
            match_beat_lag=match_beat_lag,
            cand_idx=cand_idx,
            cand_sim=cand_sim,
            cand_beat_lag=cand_beat_lag,
        )
    return CausalMotifIndex(
        match_idx=match_idx,
        match_sim=match_sim,
        match_beat_lag=match_beat_lag,
    )


def _candidate_tables(
    motif_index: CausalMotifIndex,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return ``(cand_idx, cand_sim, cand_beat_lag)`` of shape ``(N, K)``.

    Args:
        motif_index: Precomputed causal motif index for one chart.

    Returns:
        Tuple ``(cand_idx, cand_sim, cand_beat_lag)`` each shaped ``(N, K)``.
    """
    if (
        motif_index.cand_idx is not None
        and motif_index.cand_sim is not None
        and motif_index.cand_beat_lag is not None
    ):
        return motif_index.cand_idx, motif_index.cand_sim, motif_index.cand_beat_lag
    return (
        motif_index.match_idx[:, np.newaxis],
        motif_index.match_sim[:, np.newaxis],
        motif_index.match_beat_lag[:, np.newaxis],
    )


__all__ = [
    "CausalMotifIndex",
    "DEFAULT_MOTIF_FALLBACK_MIN_LAG_BEATS",
    "DEFAULT_MOTIF_FALLBACK_MIN_SIM",
    "DEFAULT_MOTIF_MIN_LAG_BEATS",
    "DEFAULT_MOTIF_MIN_SIM",
    "DEFAULT_MOTIF_TOP_K",
    "DEFAULT_MOTIF_V3_TOP_K",
    "compute_causal_motif_index",
    "compute_song_motif_embeddings",
]
