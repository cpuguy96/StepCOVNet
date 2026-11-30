"""Causal phrase-MERT motif retrieval (v1 & v2) and MERT-native onset-accent features."""

from __future__ import annotations

import dataclasses
from collections.abc import Sequence

import numpy as np

from stepcovnet.selection import constants

MERT_ACCENT_DIM = constants.MERT_ACCENT_DIM
MOTIF_FEATURE_DIM = constants.MOTIF_FEATURE_DIM
MOTIF_V2_FEATURE_DIM = constants.MOTIF_V2_FEATURE_DIM
DEFAULT_MOTIF_MIN_LAG_BEATS = 4.0
DEFAULT_MOTIF_MIN_SIM = 0.75
DEFAULT_MOTIF_TOP_K = constants.DEFAULT_MOTIF_TOP_K
DEFAULT_MOTIF_FALLBACK_MIN_LAG_BEATS = 2.0
DEFAULT_MOTIF_FALLBACK_MIN_SIM = 0.80
_MOTIF_PHASE_TOL = 0.05
_MOTIF_RHYTHM_TOL = 0.10
_MOTIF_V2_NEAR_BEST_MARGIN = 0.05
_MOTIF_V2_NEAR_BEST_MIN_SIM = 0.80
_MOTIF_BEAT_OFFSETS = (-2.0, -1.0, 0.0, 1.0, 2.0)
_ACCENT_Z_CLIP = 4.0


def motif_feature_dim(version: int = 1) -> int:
    """Return motif feature vector width for ``version`` (1 -> 40, 2 -> 84).

    Args:
        version: Motif feature schema version (``1`` or ``2``).

    Returns:
        Feature vector width in float32 scalars.

    Raises:
        ValueError: If ``version`` is not supported.
    """
    ver = int(version)
    if ver == 1:
        return MOTIF_FEATURE_DIM
    if ver == 2:
        return MOTIF_V2_FEATURE_DIM
    raise ValueError(
        f"motif version must be in {constants.VALID_MOTIF_VERSIONS}, got {version!r}"
    )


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


def _l2_normalize_rows(arr: np.ndarray, eps: float = 1e-8) -> np.ndarray:
    """Return L2-normalized copy of ``arr`` along its last axis.

    Args:
        arr: Float array of shape ``(..., D)``.
        eps: Floor preventing division by zero.

    Returns:
        Float32 unit-normalized array of the same shape.
    """
    x = np.asarray(arr, dtype=np.float32)
    norms = np.linalg.norm(x, axis=-1, keepdims=True)
    return (x / np.maximum(norms, float(eps))).astype(np.float32, copy=False)


def _clipped_zscore(values: np.ndarray) -> np.ndarray:
    """Song-z-score ``values`` and scale clipped ``[-4, 4]`` scores into ``[-1, 1]``.

    Args:
        values: 1D feature array across chart steps.

    Returns:
        Float32 array of shape ``(N,)`` bounded in ``[-1.0, 1.0]``.
    """
    arr = np.asarray(values, dtype=np.float32)
    if arr.size == 0:
        return np.zeros(0, dtype=np.float32)
    mean = float(np.mean(arr))
    std = float(np.std(arr))
    if std < 1e-6:
        return np.zeros_like(arr, dtype=np.float32)
    z = (arr - mean) / std
    return (np.clip(z, -_ACCENT_Z_CLIP, _ACCENT_Z_CLIP) / _ACCENT_Z_CLIP).astype(
        np.float32, copy=False
    )


def _circular_phase_diff(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Compute circular distance on ``[0, 1)`` beat phases.

    Args:
        a: First beat-phase array.
        b: Second beat-phase array broadcastable with ``a``.

    Returns:
        Circular absolute difference in ``[0.0, 0.5]``.
    """
    diff = np.abs(a - b)
    return np.minimum(diff, 1.0 - diff)


def compute_mert_accent_features(
    song_audio: np.ndarray | None,
    times_sec: np.ndarray,
    *,
    radius: int = constants.DDCL_AUDIO_RADIUS,
    hop_sec: float = constants.MEL_HOP_SEC,
    audio_corruption: str = constants.GROUNDING_NONE,
    corruption_seed: int = 0,
) -> np.ndarray:
    """Compute 6 song-relative MERT-native norm, attack, and sustain scalars.

    Preserves magnitude and contrast cues removed by per-step RMS normalization:
      0. ``norm_z``: song-z-scored ``||mean_mert[t]||``
      1. ``norm_contrast_2s_z``: ``||mean_mert[t]|| - mean(||mert[t-2s..t-0.1s]||)``
      2. ``attack_diff_z``: ``||post_mert[t] - pre_mert[t]||``
      3. ``attack_1mcos_z``: ``1 - cos(pre_mert[t], post_mert[t])``
      4. ``sustain_norm_ratio_z``: ``||mert[t+150..350ms]|| / ||post_mert[t]||``
      5. ``sustain_cos_z``: ``cos(post_mert[t], mert[t+150..350ms])``

    Args:
        song_audio: 100 Hz MERT feature array ``(F, D)`` or ``(F, L, D)``, or
            ``None`` (returns zeros).
        times_sec: Sorted step timestamps in seconds, shape ``(N,)``.
        radius: Frame radius around each step for pre/post attack windows.
        hop_sec: Frame hop in seconds (default ``0.01`` = 100 Hz).
        audio_corruption: ``"none"``, ``"shuffle"``, or ``"zeros"``.
        corruption_seed: Deterministic RNG seed when ``audio_corruption="shuffle"``.

    Returns:
        Float32 array of shape ``(N, MERT_ACCENT_DIM)`` bounded in ``[-1, 1]``.

    Raises:
        ValueError: If ``audio_corruption`` is invalid.
    """
    mode = str(audio_corruption).strip().lower()
    if mode not in constants.VALID_GROUNDING_MODES:
        raise ValueError(
            f"audio_corruption must be in {constants.VALID_GROUNDING_MODES}, "
            f"got {audio_corruption!r}"
        )
    times = np.asarray(times_sec, dtype=np.float64).reshape(-1)
    n_steps = int(times.shape[0])
    if (
        n_steps == 0
        or song_audio is None
        or song_audio.shape[0] == 0
        or mode == constants.GROUNDING_ZEROS
    ):
        return np.zeros((n_steps, MERT_ACCENT_DIM), dtype=np.float32)

    sa = np.asarray(song_audio, dtype=np.float32)
    n_frames = int(sa.shape[0])
    flat_frames = sa.reshape(n_frames, -1)
    frame_norms = np.linalg.norm(flat_frames, axis=-1)

    center_idx = np.clip(
        np.rint(times / float(hop_sec)).astype(np.int64),
        0,
        n_frames - 1,
    )
    r = max(1, int(radius))
    offsets = np.arange(-r, r + 1, dtype=np.int64)
    win_grid = np.clip(
        center_idx[:, np.newaxis] + offsets[np.newaxis, :], 0, n_frames - 1
    )
    wins = flat_frames[win_grid]  # (N, 2*r+1, D_flat)

    pre = wins[:, : r + 1, :].mean(axis=1)
    post = wins[:, r:, :].mean(axis=1)
    mid = wins.mean(axis=1)

    norm_mid = np.linalg.norm(mid, axis=-1)
    norm_pre = np.linalg.norm(pre, axis=-1)
    norm_post = np.linalg.norm(post, axis=-1)
    attack_diff = np.linalg.norm(post - pre, axis=-1)
    cos_pp = np.sum(pre * post, axis=-1) / np.maximum(norm_pre * norm_post, 1e-6)
    attack_1mcos = 1.0 - np.clip(cos_pp, -1.0, 1.0)

    # Local 2-second pre-onset baseline norm contrast (sampled every 50 ms).
    pre2s_off = np.arange(-200, -10, 5, dtype=np.int64)
    pre2s_grid = np.clip(
        center_idx[:, np.newaxis] + pre2s_off[np.newaxis, :], 0, n_frames - 1
    )
    norm_contrast_2s = norm_mid - frame_norms[pre2s_grid].mean(axis=1)

    # Post-onset sustain window (+150..+350 ms, sampled every 40 ms).
    sus_off = np.arange(15, 36, 4, dtype=np.int64)
    sus_grid = np.clip(
        center_idx[:, np.newaxis] + sus_off[np.newaxis, :], 0, n_frames - 1
    )
    sus = flat_frames[sus_grid].mean(axis=1)
    norm_sus = np.linalg.norm(sus, axis=-1)
    sustain_norm_ratio = norm_sus / np.maximum(norm_post, 1e-6)
    sustain_cos = np.sum(post * sus, axis=-1) / np.maximum(norm_post * norm_sus, 1e-6)

    out = np.stack(
        [
            _clipped_zscore(norm_mid),
            _clipped_zscore(norm_contrast_2s),
            _clipped_zscore(attack_diff),
            _clipped_zscore(attack_1mcos),
            _clipped_zscore(sustain_norm_ratio),
            _clipped_zscore(sustain_cos),
        ],
        axis=-1,
    ).astype(np.float32, copy=False)

    if mode == constants.GROUNDING_SHUFFLE and n_steps > 1:
        rng = np.random.default_rng(int(corruption_seed))
        out = out[rng.permutation(n_steps)].copy()
    return out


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

    sa = np.asarray(song_audio, dtype=np.float32)
    n_frames = int(sa.shape[0])
    sec_per_beat = 60.0 / max(float(bpm), 1.0)
    win_offs = np.arange(-5, 6, dtype=np.int64)

    sim_acc = np.zeros((n_steps, n_steps), dtype=np.float32)
    perm: np.ndarray | None = None
    if mode == constants.GROUNDING_SHUFFLE:
        perm = np.random.default_rng(int(corruption_seed)).permutation(n_steps)

    for beat_off in _MOTIF_BEAT_OFFSETS:
        query_sec = times + float(beat_off) * sec_per_beat
        center = np.clip(
            np.rint(query_sec / float(hop_sec)).astype(np.int64),
            0,
            n_frames - 1,
        )
        grid = np.clip(center[:, np.newaxis] + win_offs[np.newaxis, :], 0, n_frames - 1)
        chunk = sa[grid].mean(axis=1)  # (N, D) or (N, L, D)
        if chunk.ndim == 3:
            chunk = _l2_normalize_rows(chunk).reshape(n_steps, -1)
        emb = _l2_normalize_rows(chunk)
        if perm is not None:
            emb = emb[perm]
        sim_acc += emb @ emb.T
    sim_mat = sim_acc / float(len(_MOTIF_BEAT_OFFSETS))

    beats_arr = np.asarray(beats, dtype=np.float64).reshape(-1)
    bp = np.asarray(beat_phase, dtype=np.float32).reshape(-1)
    dp = np.asarray(delta_beat_prev, dtype=np.float32).reshape(-1)
    dn = np.asarray(delta_beat_next, dtype=np.float32).reshape(-1)

    idx = np.arange(n_steps, dtype=np.int64)
    beat_diff = beats_arr[:, np.newaxis] - beats_arr[np.newaxis, :]
    rhythm_ok = (
        (idx[np.newaxis, :] < idx[:, np.newaxis])
        & (
            _circular_phase_diff(bp[:, np.newaxis], bp[np.newaxis, :])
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
        if np.any(no_primary):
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


def _scale_sim(sim: float, min_sim: float) -> float:
    denom = max(1.0 - float(min_sim), 1e-6)
    return float(np.clip((float(sim) - float(min_sim)) / denom, 0.0, 1.0))


def _scale_lag(beat_lag: float) -> float:
    return float(
        np.clip(np.log1p(max(0.0, float(beat_lag))) / np.log1p(256.0), 0.0, 1.0)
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


def _score_candidate_step(
    t_idx: int,
    j_idx: int,
    past_arrow_codes: np.ndarray | Sequence[int],
) -> tuple[int, int]:
    """Score one causal candidate ``j_idx`` by prev-1/prev-2 Klein-4 alignment.

    Returns ``(score, m_star)`` where ``score`` is:
      - ``3``: 2-step Klein-4 lock (``t-1`` and ``t-2`` match via same ``m``)
      - ``2``: 1-step exact (``m=0``) or L<->R mirror (``m=1``)
      - ``1``: 1-step D<->U mirror (``m=2``) or 180-deg mirror (``m=3``)
      - ``0``: no Klein-4 prev-step alignment (``m_star=-1``)

    Args:
        t_idx: Current step index.
        j_idx: Strictly earlier candidate step index.
        past_arrow_codes: Previously placed/generated arrow codes.

    Returns:
        Tuple ``(score, m_star)``.
    """
    n_past = len(past_arrow_codes)
    if t_idx < 1 or j_idx < 1 or (t_idx - 1) >= n_past:
        return 0, -1
    prev1_t = int(past_arrow_codes[t_idx - 1])
    prev1_j = int(past_arrow_codes[j_idx - 1])
    p1 = (
        prev1_t == prev1_j,
        prev1_t == int(constants.MIRROR_TABLES[1, prev1_j]),
        prev1_t == int(constants.MIRROR_TABLES[2, prev1_j]),
        prev1_t == int(constants.MIRROR_TABLES[3, prev1_j]),
    )
    if t_idx >= 2 and j_idx >= 2:
        prev2_t = int(past_arrow_codes[t_idx - 2])
        prev2_j = int(past_arrow_codes[j_idx - 2])
        for m in range(4):
            if p1[m] and prev2_t == int(constants.MIRROR_TABLES[m, prev2_j]):
                return 3, m
    if p1[0]:
        return 2, 0
    if p1[1]:
        return 2, 1
    if p1[2]:
        return 1, 2
    if p1[3]:
        return 1, 3
    return 0, -1


def motif_features_for_step(
    t_idx: int,
    past_arrow_codes: np.ndarray | Sequence[int],
    motif_index: CausalMotifIndex,
    *,
    min_sim: float = DEFAULT_MOTIF_MIN_SIM,
    version: int = 1,
) -> np.ndarray:
    """Build the causal motif feature vector (40-dim v1 or 84-dim v2) for ``t_idx``.

    Version 1 layout (40 float32 scalars):
      - ``[0:3]``: ``[has_match, sim_scaled, log_beat_lag]``
      - ``[3:19]``: 16-dim bag-of-arrows for ``past_arrow_codes[j]``
      - ``[19:35]``: 16-dim bag-of-arrows for ``mirror_LR(past_arrow_codes[j])``
      - ``[35:40]``: prev-1 alignment flags ``(t-1 vs j-1)``:
        ``[exact, lr_mirror, du_mirror, rot180_mirror, same_note_kind]``

    Version 2 layout (84 float32 scalars):
      - ``[0:40]``: identical to Version 1 for top-audio candidate ``j_audio``
      - ``[40:44]``: prev-2 alignment flags ``(t-2 vs j_audio-2)``:
        ``[p2_exact, p2_lr, p2_consistent_k4_lock, p2_same_kind]``
      - ``[44:48]``: prev-aligned candidate metadata:
        ``[has_aligned, aligned_switched, aligned_sim_scaled, aligned_log_lag]``
      - ``[48:64]``: 16-dim bag-of-arrows for ``M*(past_arrow_codes[j_aligned])``
      - ``[64:80]``: 16-dim bag-of-arrows for ``mirror_LR(M*(past[j_aligned]))``
      - ``[80:84]``: one-hot Klein-4 transform ``M*`` (``[id, LR, DU, rot180]``;
        all zeros if no prev-step Klein-4 match was found)

    Args:
        t_idx: Target step index ``t``.
        past_arrow_codes: Previously placed/generated arrow codes covering at
            least ``[0 .. t_idx - 1]``.
        motif_index: Precomputed :class:`CausalMotifIndex` for this chart.
        min_sim: Similarity floor used to normalize ``sim_scaled``.
        version: Motif schema version (``1`` or ``2``).

    Returns:
        Float32 array of shape ``(motif_feature_dim(version),)``.
    """
    ver = int(version)
    dim = motif_feature_dim(ver)
    out = np.zeros((dim,), dtype=np.float32)
    j_audio = int(motif_index.match_idx[t_idx])
    n_past = len(past_arrow_codes)
    if j_audio < 0 or j_audio >= t_idx or j_audio >= n_past:
        return out

    code_j = int(past_arrow_codes[j_audio])
    lr_code_j = int(constants.MIRROR_TABLES[1, code_j])
    sim_audio = float(motif_index.match_sim[t_idx])

    out[0] = 1.0
    out[1] = _scale_sim(sim_audio, min_sim)
    out[2] = _scale_lag(float(motif_index.match_beat_lag[t_idx]))
    out[3:19] = constants.BAG_OF_ARROWS_TABLE[code_j, :16]
    out[19:35] = constants.BAG_OF_ARROWS_TABLE[lr_code_j, :16]

    p1_flags = (False, False, False, False)
    if t_idx >= 1 and j_audio >= 1 and (t_idx - 1) < n_past:
        prev1_t = int(past_arrow_codes[t_idx - 1])
        prev1_j = int(past_arrow_codes[j_audio - 1])
        p1_flags = (
            prev1_t == prev1_j,
            prev1_t == int(constants.MIRROR_TABLES[1, prev1_j]),
            prev1_t == int(constants.MIRROR_TABLES[2, prev1_j]),
            prev1_t == int(constants.MIRROR_TABLES[3, prev1_j]),
        )
        out[35] = 1.0 if p1_flags[0] else 0.0
        out[36] = 1.0 if p1_flags[1] else 0.0
        out[37] = 1.0 if p1_flags[2] else 0.0
        out[38] = 1.0 if p1_flags[3] else 0.0
        out[39] = (
            1.0
            if int(constants.ARROW_TO_NOTE_KIND[prev1_t])
            == int(constants.ARROW_TO_NOTE_KIND[prev1_j])
            else 0.0
        )

    if ver == 1:
        return out

    # Block 1 extension: prev-2 alignment flags on j_audio.
    if t_idx >= 2 and j_audio >= 2 and (t_idx - 1) < n_past:
        prev2_t = int(past_arrow_codes[t_idx - 2])
        prev2_j = int(past_arrow_codes[j_audio - 2])
        p2_0 = prev2_t == prev2_j
        p2_1 = prev2_t == int(constants.MIRROR_TABLES[1, prev2_j])
        p2_2 = prev2_t == int(constants.MIRROR_TABLES[2, prev2_j])
        p2_3 = prev2_t == int(constants.MIRROR_TABLES[3, prev2_j])
        out[40] = 1.0 if p2_0 else 0.0
        out[41] = 1.0 if p2_1 else 0.0
        out[42] = (
            1.0
            if (
                (p1_flags[0] and p2_0)
                or (p1_flags[1] and p2_1)
                or (p1_flags[2] and p2_2)
                or (p1_flags[3] and p2_3)
            )
            else 0.0
        )
        out[43] = (
            1.0
            if int(constants.ARROW_TO_NOTE_KIND[prev2_t])
            == int(constants.ARROW_TO_NOTE_KIND[prev2_j])
            else 0.0
        )

    # Block 2: strictly causal prev-aligned multi-candidate reranking + Klein-4 transform.
    cand_idx, cand_sim, cand_lag = _candidate_tables(motif_index)
    k_cap = int(cand_idx.shape[1])
    near_thresh = max(
        _MOTIF_V2_NEAR_BEST_MIN_SIM, sim_audio - _MOTIF_V2_NEAR_BEST_MARGIN
    )

    best_score = -1
    best_m = -1
    best_j = j_audio
    best_sim = sim_audio
    best_lag = float(motif_index.match_beat_lag[t_idx])
    for k in range(k_cap):
        jk = int(cand_idx[t_idx, k])
        if jk < 0 or jk >= t_idx or jk >= n_past:
            continue
        sk = float(cand_sim[t_idx, k])
        if k > 0 and sk < near_thresh:
            continue
        score, m_star = _score_candidate_step(t_idx, jk, past_arrow_codes)
        if score > best_score:
            best_score = score
            best_m = m_star
            best_j = jk
            best_sim = sk
            best_lag = float(cand_lag[t_idx, k])

    apply_m = best_m if best_m >= 0 else 0
    aligned_code = int(constants.MIRROR_TABLES[apply_m, int(past_arrow_codes[best_j])])
    aligned_lr_code = int(constants.MIRROR_TABLES[1, aligned_code])

    out[44] = 1.0
    out[45] = 1.0 if best_j != j_audio else 0.0
    out[46] = _scale_sim(best_sim, min_sim)
    out[47] = _scale_lag(best_lag)
    out[48:64] = constants.BAG_OF_ARROWS_TABLE[aligned_code, :16]
    out[64:80] = constants.BAG_OF_ARROWS_TABLE[aligned_lr_code, :16]
    if best_m >= 0:
        out[80 + best_m] = 1.0
    return out


def compute_motif_features_sequence(
    arrow_codes: np.ndarray,
    motif_index: CausalMotifIndex,
    *,
    min_sim: float = DEFAULT_MOTIF_MIN_SIM,
    version: int = 1,
) -> np.ndarray:
    """Vectorized causal motif features ``(N, D)`` for teacher-forced training/eval.

    Produces bit-exact outputs to calling :func:`motif_features_for_step` across
    ``t = 0 .. N - 1``. Because ``arrow_codes`` should already have any mirror
    augmentation applied and the 4-way Klein-4 mirror group is Abelian, the
    resulting features are strictly mirror-equivariant for both v1 and v2.

    Args:
        arrow_codes: Int64 chart arrow sequence of shape ``(N,)`` (already
            mirrored if training with mirror augmentation).
        motif_index: Precomputed :class:`CausalMotifIndex` for this chart.
        min_sim: Similarity floor used to normalize ``sim_scaled``.
        version: Motif schema version (``1`` -> 40 dims, ``2`` -> 84 dims).

    Returns:
        Float32 array of shape ``(N, motif_feature_dim(version))``.
    """
    ver = int(version)
    dim = motif_feature_dim(ver)
    codes = np.asarray(arrow_codes, dtype=np.int64).reshape(-1)
    n_steps = int(codes.shape[0])
    out = np.zeros((n_steps, dim), dtype=np.float32)
    if n_steps == 0:
        return out

    idx = np.arange(n_steps, dtype=np.int64)
    j = motif_index.match_idx
    valid = (j >= 0) & (j < idx)
    if not np.any(valid):
        return out

    v_t = idx[valid]
    v_j = j[valid]
    code_j = codes[v_j]
    lr_code_j = constants.MIRROR_TABLES[1, code_j]

    denom = max(1.0 - float(min_sim), 1e-6)
    sim_scaled = np.clip(
        (motif_index.match_sim[v_t] - float(min_sim)) / denom, 0.0, 1.0
    ).astype(np.float32)
    lag_scaled = np.clip(
        np.log1p(np.maximum(0.0, motif_index.match_beat_lag[v_t])) / np.log1p(256.0),
        0.0,
        1.0,
    ).astype(np.float32)

    out[v_t, 0] = 1.0
    out[v_t, 1] = sim_scaled
    out[v_t, 2] = lag_scaled
    out[v_t, 3:19] = constants.BAG_OF_ARROWS_TABLE[code_j, :16]
    out[v_t, 19:35] = constants.BAG_OF_ARROWS_TABLE[lr_code_j, :16]

    prev_valid = (v_t >= 1) & (v_j >= 1)
    if np.any(prev_valid):
        pt_idx = v_t[prev_valid]
        pj_idx = v_j[prev_valid]
        prev1_t = codes[pt_idx - 1]
        prev1_j = codes[pj_idx - 1]
        out[pt_idx, 35] = (prev1_t == prev1_j).astype(np.float32)
        out[pt_idx, 36] = (prev1_t == constants.MIRROR_TABLES[1, prev1_j]).astype(
            np.float32
        )
        out[pt_idx, 37] = (prev1_t == constants.MIRROR_TABLES[2, prev1_j]).astype(
            np.float32
        )
        out[pt_idx, 38] = (prev1_t == constants.MIRROR_TABLES[3, prev1_j]).astype(
            np.float32
        )
        out[pt_idx, 39] = (
            constants.ARROW_TO_NOTE_KIND[prev1_t]
            == constants.ARROW_TO_NOTE_KIND[prev1_j]
        ).astype(np.float32)

    if ver == 1:
        return out

    # Block 1 extension: prev-2 alignment flags on j_audio.
    prev2_valid = (v_t >= 2) & (v_j >= 2)
    if np.any(prev2_valid):
        p2t_idx = v_t[prev2_valid]
        p2j_idx = v_j[prev2_valid]
        p1_t = codes[p2t_idx - 1]
        p1_j = codes[p2j_idx - 1]
        p2_t = codes[p2t_idx - 2]
        p2_j = codes[p2j_idx - 2]
        p2_0 = p2_t == p2_j
        p2_1 = p2_t == constants.MIRROR_TABLES[1, p2_j]
        p2_2 = p2_t == constants.MIRROR_TABLES[2, p2_j]
        p2_3 = p2_t == constants.MIRROR_TABLES[3, p2_j]
        k4_lock = (
            ((p1_t == p1_j) & p2_0)
            | ((p1_t == constants.MIRROR_TABLES[1, p1_j]) & p2_1)
            | ((p1_t == constants.MIRROR_TABLES[2, p1_j]) & p2_2)
            | ((p1_t == constants.MIRROR_TABLES[3, p1_j]) & p2_3)
        )
        out[p2t_idx, 40] = p2_0.astype(np.float32)
        out[p2t_idx, 41] = p2_1.astype(np.float32)
        out[p2t_idx, 42] = k4_lock.astype(np.float32)
        out[p2t_idx, 43] = (
            constants.ARROW_TO_NOTE_KIND[p2_t] == constants.ARROW_TO_NOTE_KIND[p2_j]
        ).astype(np.float32)

    # Block 2: vectorized top-K causal prev-aligned reranking + Klein-4 transform.
    cand_idx_all, cand_sim_all, cand_lag_all = _candidate_tables(motif_index)
    c_idx = cand_idx_all[v_t]  # (M, K)
    c_sim = cand_sim_all[v_t]  # (M, K)
    c_lag = cand_lag_all[v_t]  # (M, K)
    m_count, k_cap = int(c_idx.shape[0]), int(c_idx.shape[1])

    near_thresh = np.maximum(
        np.float32(_MOTIF_V2_NEAR_BEST_MIN_SIM),
        motif_index.match_sim[v_t] - np.float32(_MOTIF_V2_NEAR_BEST_MARGIN),
    )
    k_cols = np.arange(k_cap, dtype=np.int64)[np.newaxis, :]
    c_valid = (c_idx >= 0) & (c_idx < v_t[:, np.newaxis])
    c_eligible = c_valid & ((k_cols == 0) | (c_sim >= near_thresh[:, np.newaxis]))

    scores = np.where(c_eligible, 0, -1).astype(np.int8)
    m_stars = np.full((m_count, k_cap), -1, dtype=np.int8)

    can_p1 = c_eligible & (v_t[:, np.newaxis] >= 1) & (c_idx >= 1)
    safe_t1 = np.maximum(v_t[:, np.newaxis] - 1, 0)
    safe_j1 = np.maximum(c_idx - 1, 0)
    p1_t_grid = codes[safe_t1]
    p1_j_grid = codes[safe_j1]
    p1_m0 = can_p1 & (p1_t_grid == p1_j_grid)
    p1_m1 = can_p1 & (p1_t_grid == constants.MIRROR_TABLES[1, p1_j_grid])
    p1_m2 = can_p1 & (p1_t_grid == constants.MIRROR_TABLES[2, p1_j_grid])
    p1_m3 = can_p1 & (p1_t_grid == constants.MIRROR_TABLES[3, p1_j_grid])

    # Apply scores in ascending priority order so higher-priority matches win.
    # Priority: score 1 (m=3 < m=2), score 2 (m=1 < m=0), score 3 (m=3 < m=2 < m=1 < m=0).
    scores = np.where(p1_m3, 1, scores)
    m_stars = np.where(p1_m3, 3, m_stars)
    scores = np.where(p1_m2, 1, scores)
    m_stars = np.where(p1_m2, 2, m_stars)
    scores = np.where(p1_m1, 2, scores)
    m_stars = np.where(p1_m1, 1, m_stars)
    scores = np.where(p1_m0, 2, scores)
    m_stars = np.where(p1_m0, 0, m_stars)

    can_p2 = can_p1 & (v_t[:, np.newaxis] >= 2) & (c_idx >= 2)
    safe_t2 = np.maximum(v_t[:, np.newaxis] - 2, 0)
    safe_j2 = np.maximum(c_idx - 2, 0)
    p2_t_grid = codes[safe_t2]
    p2_j_grid = codes[safe_j2]
    for m_val, p1_m in ((3, p1_m3), (2, p1_m2), (1, p1_m1), (0, p1_m0)):
        both_m = (
            can_p2 & p1_m & (p2_t_grid == constants.MIRROR_TABLES[m_val, p2_j_grid])
        )
        scores = np.where(both_m, 3, scores)
        m_stars = np.where(both_m, m_val, m_stars)

    best_k = np.argmax(scores, axis=1)
    row_i = np.arange(m_count, dtype=np.int64)
    best_j = c_idx[row_i, best_k]
    best_sim = c_sim[row_i, best_k]
    best_lag = c_lag[row_i, best_k]
    best_m = m_stars[row_i, best_k]

    apply_m = np.where(best_m >= 0, best_m, 0)
    aligned_code = constants.MIRROR_TABLES[apply_m, codes[best_j]]
    aligned_lr_code = constants.MIRROR_TABLES[1, aligned_code]

    out[v_t, 44] = 1.0
    out[v_t, 45] = (best_j != v_j).astype(np.float32)
    out[v_t, 46] = np.clip((best_sim - float(min_sim)) / denom, 0.0, 1.0).astype(
        np.float32
    )
    out[v_t, 47] = np.clip(
        np.log1p(np.maximum(0.0, best_lag)) / np.log1p(256.0), 0.0, 1.0
    ).astype(np.float32)
    out[v_t, 48:64] = constants.BAG_OF_ARROWS_TABLE[aligned_code, :16]
    out[v_t, 64:80] = constants.BAG_OF_ARROWS_TABLE[aligned_lr_code, :16]
    has_m = best_m >= 0
    if np.any(has_m):
        out[v_t[has_m], 80 + best_m[has_m]] = 1.0

    return out
