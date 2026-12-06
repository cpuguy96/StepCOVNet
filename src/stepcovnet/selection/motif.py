"""Causal phrase-MERT motif retrieval (v1 & v2) and MERT-native onset-accent features."""

from __future__ import annotations

import dataclasses
import math
from collections.abc import Sequence

import numpy as np

from stepcovnet.selection import constants

MERT_ACCENT_DIM = constants.MERT_ACCENT_DIM
SUSTAIN_TO_NEXT_DIM = constants.SUSTAIN_TO_NEXT_DIM
FUTURE_RHYTHM_LOOKAHEAD_DIM = constants.FUTURE_RHYTHM_LOOKAHEAD_DIM
MOTIF_FEATURE_DIM = constants.MOTIF_FEATURE_DIM
MOTIF_V2_FEATURE_DIM = constants.MOTIF_V2_FEATURE_DIM
MOTIF_V3_CAND_DIM = constants.MOTIF_V3_CAND_DIM
MOTIF_V3_RHYTHM_CONTEXT_DIM = constants.MOTIF_V3_RHYTHM_CONTEXT_DIM
MOTIF_V3_CAND_PLUS_DIM = constants.MOTIF_V3_CAND_PLUS_DIM
DEFAULT_MOTIF_MIN_LAG_BEATS = 4.0
DEFAULT_MOTIF_MIN_SIM = 0.75
DEFAULT_MOTIF_TOP_K = constants.DEFAULT_MOTIF_TOP_K
DEFAULT_MOTIF_V3_TOP_K = constants.DEFAULT_MOTIF_V3_TOP_K
DEFAULT_MOTIF_FALLBACK_MIN_LAG_BEATS = 2.0
DEFAULT_MOTIF_FALLBACK_MIN_SIM = 0.80
_MOTIF_PHASE_TOL = 0.05
_MOTIF_RHYTHM_TOL = 0.10
_MOTIF_V2_NEAR_BEST_MARGIN = 0.05
_MOTIF_V2_NEAR_BEST_MIN_SIM = 0.80
_MOTIF_BEAT_OFFSETS = (-2.0, -1.0, 0.0, 1.0, 2.0)
_ACCENT_Z_CLIP = 4.0
_INV_LOG1P_256 = 1.0 / math.log1p(256.0)
_BAG_OF_ARROWS_16: np.ndarray = np.ascontiguousarray(
    constants.BAG_OF_ARROWS_TABLE[:, :16]
)


def _build_du_step_transition_table() -> np.ndarray:
    """Build ``(256,)`` lookup: +1 single D/U, 0 release-only/empty, -1 other.

    Returns:
        Int64 lookup table of length ``constants.N_ARROW_CLASSES``.
    """
    tbl = np.zeros((constants.N_ARROW_CLASSES,), dtype=np.int64)
    for code in range(constants.N_ARROW_CLASSES):
        row = constants.ARROW_TO_DIGITS[code]
        pressed = [p for p in range(constants.N_PANELS) if int(row[p]) in (1, 2)]
        if not pressed:
            tbl[code] = 0
        elif len(pressed) == 1 and pressed[0] in (1, 2):
            tbl[code] = 1
        else:
            tbl[code] = -1
    return tbl


_DU_STEP_TRANSITION: np.ndarray = _build_du_step_transition_table()


def motif_feature_dim(version: int = 1) -> int:
    """Return motif feature vector width for ``version`` (1 -> 40, 2/3 -> 84).

    Args:
        version: Motif feature schema version (``1``, ``2``, or ``3``).

    Returns:
        Feature vector width in float32 scalars.

    Raises:
        ValueError: If ``version`` is not supported.
    """
    ver = int(version)
    if ver == 1:
        return MOTIF_FEATURE_DIM
    if ver in (2, 3):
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

    n_frames = int(song_audio.shape[0])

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
    # Gather only the frames needed for steps rather than casting the full song.
    wins = np.asarray(song_audio[win_grid], dtype=np.float32).reshape(
        n_steps, 2 * r + 1, -1
    )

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
    u_pre2s, inv_pre2s = np.unique(pre2s_grid, return_inverse=True)
    u_pre2s_flat = np.asarray(song_audio[u_pre2s], dtype=np.float32).reshape(
        int(u_pre2s.shape[0]), -1
    )
    u_pre2s_norms = np.linalg.norm(u_pre2s_flat, axis=-1)
    norm_contrast_2s = norm_mid - u_pre2s_norms[inv_pre2s].reshape(
        n_steps, len(pre2s_off)
    ).mean(axis=1)

    # Post-onset sustain window (+150..+350 ms, sampled every 40 ms).
    sus_off = np.arange(15, 36, 4, dtype=np.int64)
    sus_grid = np.clip(
        center_idx[:, np.newaxis] + sus_off[np.newaxis, :], 0, n_frames - 1
    )
    sus = (
        np.asarray(song_audio[sus_grid], dtype=np.float32)
        .reshape(n_steps, len(sus_off), -1)
        .mean(axis=1)
    )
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

    n_frames = int(song_audio.shape[0])
    sec_per_beat = 60.0 / max(float(bpm), 1.0)
    win_offs = np.arange(-5, 6, dtype=np.int64)

    perm: np.ndarray | None = None
    if mode == constants.GROUNDING_SHUFFLE:
        perm = np.random.default_rng(int(corruption_seed)).permutation(n_steps)

    # Deduplicate frame centers across the 5 beat offsets before gathering/normalizing.
    beat_secs = np.asarray(_MOTIF_BEAT_OFFSETS, dtype=np.float64) * sec_per_beat
    centers = np.clip(
        np.rint(
            (times[np.newaxis, :] + beat_secs[:, np.newaxis]) / float(hop_sec)
        ).astype(np.int64),
        0,
        n_frames - 1,
    )
    u_centers, inv_c = np.unique(centers, return_inverse=True)
    u_grid = np.clip(
        u_centers[:, np.newaxis] + win_offs[np.newaxis, :], 0, n_frames - 1
    )
    u_chunk = song_audio[u_grid].mean(axis=1, dtype=np.float32)
    if u_chunk.ndim == 3:
        u_chunk = _l2_normalize_rows(u_chunk).reshape(int(u_centers.shape[0]), -1)
    u_emb = _l2_normalize_rows(u_chunk)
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


_INV_LOG1P_256 = 1.0 / math.log1p(256.0)


def _scale_sim(sim: float, min_sim: float) -> float:
    denom = 1.0 - float(min_sim)
    if denom < 1e-6:
        denom = 1e-6
    val = (float(sim) - float(min_sim)) / denom
    if val <= 0.0:
        return 0.0
    if val >= 1.0:
        return 1.0
    return val


def _scale_lag(beat_lag: float) -> float:
    lag = float(beat_lag)
    if lag <= 0.0:
        return 0.0
    val = math.log1p(lag) * _INV_LOG1P_256
    return 1.0 if val >= 1.0 else val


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
    mirror_tbl = constants.MIRROR_TABLES
    note_kind_tbl = constants.ARROW_TO_NOTE_KIND
    lr_code_j = int(mirror_tbl[1, code_j])
    sim_audio = float(motif_index.match_sim[t_idx])
    lag_audio = float(motif_index.match_beat_lag[t_idx])
    min_sim_f = float(min_sim)
    denom = max(1.0 - min_sim_f, 1e-6)

    s_scaled = (sim_audio - min_sim_f) / denom
    out[0] = 1.0
    out[1] = 0.0 if s_scaled <= 0.0 else (1.0 if s_scaled >= 1.0 else s_scaled)
    out[2] = (
        0.0 if lag_audio <= 0.0 else min(1.0, math.log1p(lag_audio) * _INV_LOG1P_256)
    )
    out[3:19] = _BAG_OF_ARROWS_16[code_j]
    out[19:35] = _BAG_OF_ARROWS_16[lr_code_j]

    p1_0 = p1_1 = p1_2 = p1_3 = False
    has_t1 = t_idx >= 1 and (t_idx - 1) < n_past
    prev1_t = int(past_arrow_codes[t_idx - 1]) if has_t1 else -1
    if has_t1 and j_audio >= 1:
        prev1_j = int(past_arrow_codes[j_audio - 1])
        p1_0 = prev1_t == prev1_j
        p1_1 = prev1_t == int(mirror_tbl[1, prev1_j])
        p1_2 = prev1_t == int(mirror_tbl[2, prev1_j])
        p1_3 = prev1_t == int(mirror_tbl[3, prev1_j])
        if p1_0:
            out[35] = 1.0
        if p1_1:
            out[36] = 1.0
        if p1_2:
            out[37] = 1.0
        if p1_3:
            out[38] = 1.0
        if int(note_kind_tbl[prev1_t]) == int(note_kind_tbl[prev1_j]):
            out[39] = 1.0

    if ver == 1:
        return out

    # Block 1 extension: prev-2 alignment flags on j_audio.
    has_t2 = t_idx >= 2 and (t_idx - 1) < n_past
    prev2_t = int(past_arrow_codes[t_idx - 2]) if has_t2 else -1
    if has_t2 and j_audio >= 2:
        prev2_j = int(past_arrow_codes[j_audio - 2])
        p2_0 = prev2_t == prev2_j
        p2_1 = prev2_t == int(mirror_tbl[1, prev2_j])
        p2_2 = prev2_t == int(mirror_tbl[2, prev2_j])
        p2_3 = prev2_t == int(mirror_tbl[3, prev2_j])
        if p2_0:
            out[40] = 1.0
        if p2_1:
            out[41] = 1.0
        if (p1_0 and p2_0) or (p1_1 and p2_1) or (p1_2 and p2_2) or (p1_3 and p2_3):
            out[42] = 1.0
        if int(note_kind_tbl[prev2_t]) == int(note_kind_tbl[prev2_j]):
            out[43] = 1.0

    # Block 2: strictly causal prev-aligned multi-candidate reranking + Klein-4 transform.
    cand_idx_arr = motif_index.cand_idx
    best_m = -1
    best_j = j_audio
    best_sim = sim_audio
    best_lag = lag_audio
    if (
        cand_idx_arr is not None
        and motif_index.cand_sim is not None
        and motif_index.cand_beat_lag is not None
    ):
        c_idx_row = cand_idx_arr[t_idx]
        c_sim_row = motif_index.cand_sim[t_idx]
        c_lag_row = motif_index.cand_beat_lag[t_idx]
        k_cap = int(c_idx_row.shape[0])
        near_thresh = max(
            _MOTIF_V2_NEAR_BEST_MIN_SIM, sim_audio - _MOTIF_V2_NEAR_BEST_MARGIN
        )
        best_score = -1
        for k in range(k_cap):
            jk = int(c_idx_row[k])
            if jk < 0 or jk >= t_idx or jk >= n_past:
                continue
            sk = float(c_sim_row[k])
            if k > 0 and sk < near_thresh:
                continue
            score = 0
            m_star = -1
            if has_t1 and jk >= 1:
                pj1 = int(past_arrow_codes[jk - 1])
                q0 = prev1_t == pj1
                q1 = prev1_t == int(mirror_tbl[1, pj1])
                q2 = prev1_t == int(mirror_tbl[2, pj1])
                q3 = prev1_t == int(mirror_tbl[3, pj1])
                if has_t2 and jk >= 2:
                    pj2 = int(past_arrow_codes[jk - 2])
                    if q0 and prev2_t == pj2:
                        score, m_star = 3, 0
                    elif q1 and prev2_t == int(mirror_tbl[1, pj2]):
                        score, m_star = 3, 1
                    elif q2 and prev2_t == int(mirror_tbl[2, pj2]):
                        score, m_star = 3, 2
                    elif q3 and prev2_t == int(mirror_tbl[3, pj2]):
                        score, m_star = 3, 3
                if score == 0:
                    if q0:
                        score, m_star = 2, 0
                    elif q1:
                        score, m_star = 2, 1
                    elif q2:
                        score, m_star = 1, 2
                    elif q3:
                        score, m_star = 1, 3
            if score > best_score:
                best_score = score
                best_m = m_star
                best_j = jk
                best_sim = sk
                best_lag = float(c_lag_row[k])
    elif has_t1 and j_audio >= 1:
        if has_t2 and j_audio >= 2:
            if p1_0 and out[40] > 0.0:
                best_m = 0
            elif p1_1 and out[41] > 0.0:
                best_m = 1
            elif p1_2 and prev2_t == int(
                mirror_tbl[2, int(past_arrow_codes[j_audio - 2])]
            ):
                best_m = 2
            elif p1_3 and prev2_t == int(
                mirror_tbl[3, int(past_arrow_codes[j_audio - 2])]
            ):
                best_m = 3
        if best_m < 0:
            if p1_0:
                best_m = 0
            elif p1_1:
                best_m = 1
            elif p1_2:
                best_m = 2
            elif p1_3:
                best_m = 3

    apply_m = best_m if best_m >= 0 else 0
    aligned_code = int(mirror_tbl[apply_m, int(past_arrow_codes[best_j])])
    aligned_lr_code = int(mirror_tbl[1, aligned_code])

    bs_scaled = (best_sim - min_sim_f) / denom
    out[44] = 1.0
    if best_j != j_audio:
        out[45] = 1.0
    out[46] = 0.0 if bs_scaled <= 0.0 else (1.0 if bs_scaled >= 1.0 else bs_scaled)
    out[47] = (
        0.0 if best_lag <= 0.0 else min(1.0, math.log1p(best_lag) * _INV_LOG1P_256)
    )
    out[48:64] = _BAG_OF_ARROWS_16[aligned_code]
    out[64:80] = _BAG_OF_ARROWS_16[aligned_lr_code]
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
    out[v_t, 3:19] = _BAG_OF_ARROWS_16[code_j]
    out[v_t, 19:35] = _BAG_OF_ARROWS_16[lr_code_j]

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
        np.log1p(np.maximum(0.0, best_lag)) * _INV_LOG1P_256, 0.0, 1.0
    ).astype(np.float32)
    out[v_t, 48:64] = _BAG_OF_ARROWS_16[aligned_code]
    out[v_t, 64:80] = _BAG_OF_ARROWS_16[aligned_lr_code]
    has_m = best_m >= 0
    if np.any(has_m):
        out[v_t[has_m], 80 + best_m[has_m]] = 1.0

    return out


def compute_sustain_to_next_features(
    song_audio: np.ndarray | None,
    times_sec: np.ndarray,
    delta_beat_prev: np.ndarray,
    delta_beat_next: np.ndarray,
    *,
    radius: int = constants.DDCL_AUDIO_RADIUS,
    hop_sec: float = constants.MEL_HOP_SEC,
    audio_corruption: str = constants.GROUNDING_NONE,
    corruption_seed: int = 0,
) -> np.ndarray:
    """Compute 6 causal-safe sustain-to-next-step and multi-horizon rhythm scalars.

    Uses strictly audio and placement timings (ZERO future arrow/hold labels):
      0. ``mert_cos_mid_z``: song-z-scored ``cos(post_mert[t], mid_mert(t, t+1))``
      1. ``norm_ratio_mid_z``: song-z-scored ``||mid_mert(t, t+1)|| / ||post_mert[t]||``
      2. ``dt_next_t0``: ``log1p(delta_beat_next[t]) / log1p(MAX_DELTA_BEATS)``
      3. ``dt_next_t1``: ``log1p(delta_beat_next[t + 1]) / log1p(MAX_DELTA_BEATS)``
      4. ``dt_next_t2``: ``log1p(delta_beat_next[t + 2]) / log1p(MAX_DELTA_BEATS)``
      5. ``is_fast_into_gap``: ``1.0`` iff ``0 < dt_prev[t] <= 0.26`` and
         ``dt_next[t] >= 0.75``

    Args:
        song_audio: 100 Hz audio array ``(F, D)`` or ``(F, ...)``, or ``None``.
        times_sec: Sorted step timestamps in seconds, shape ``(N,)``.
        delta_beat_prev: Beat gap since previous step, shape ``(N,)``.
        delta_beat_next: Beat gap to next step, shape ``(N,)``.
        radius: Frame radius for post-onset MERT window.
        hop_sec: Frame hop in seconds (default ``0.01`` = 100 Hz).
        audio_corruption: ``"none"``, ``"shuffle"``, or ``"zeros"``.
        corruption_seed: Deterministic RNG seed when ``audio_corruption="shuffle"``.

    Returns:
        Float32 array of shape ``(N, constants.SUSTAIN_TO_NEXT_DIM)``.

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
    dp = np.asarray(delta_beat_prev, dtype=np.float32).reshape(-1)
    dn = np.asarray(delta_beat_next, dtype=np.float32).reshape(-1)
    n_steps = int(times.shape[0])
    out = np.zeros((n_steps, SUSTAIN_TO_NEXT_DIM), dtype=np.float32)
    if n_steps == 0:
        return out

    denom = float(np.log1p(constants.MAX_DELTA_BEATS))
    dn_clipped = np.clip(dn, 0.0, constants.MAX_DELTA_BEATS)
    dn_scaled = (np.log1p(dn_clipped) / denom).astype(np.float32)
    out[:, 2] = dn_scaled
    if n_steps > 1:
        out[:-1, 3] = dn_scaled[1:]
    if n_steps > 2:
        out[:-2, 4] = dn_scaled[2:]
    out[:, 5] = ((dp > 0.0) & (dp <= 0.26) & (dn >= 0.75)).astype(np.float32)

    if (
        n_steps <= 1
        or song_audio is None
        or song_audio.shape[0] == 0
        or mode == constants.GROUNDING_ZEROS
    ):
        return out

    sa = np.asarray(song_audio, dtype=np.float32)
    n_frames = int(sa.shape[0])
    flat_frames = sa.reshape(n_frames, -1)

    center_idx = np.clip(
        np.rint(times[:-1] / float(hop_sec)).astype(np.int64),
        0,
        n_frames - 1,
    )
    r = max(1, int(radius))
    post_off = np.arange(0, r + 1, dtype=np.int64)
    post_grid = np.clip(
        center_idx[:, np.newaxis] + post_off[np.newaxis, :], 0, n_frames - 1
    )
    post_vec = flat_frames[post_grid].mean(axis=1)

    mid_times = 0.5 * (times[:-1] + times[1:])
    mid_idx = np.clip(
        np.rint(mid_times / float(hop_sec)).astype(np.int64),
        0,
        n_frames - 1,
    )
    mid_off = np.arange(-2, 3, dtype=np.int64)
    mid_grid = np.clip(mid_idx[:, np.newaxis] + mid_off[np.newaxis, :], 0, n_frames - 1)
    mid_vec = flat_frames[mid_grid].mean(axis=1)

    norm_post = np.linalg.norm(post_vec, axis=-1)
    norm_mid = np.linalg.norm(mid_vec, axis=-1)
    cos_mid = np.clip(
        np.sum(post_vec * mid_vec, axis=-1) / np.maximum(norm_post * norm_mid, 1e-6),
        -1.0,
        1.0,
    )
    ratio_mid = norm_mid / np.maximum(norm_post, 1e-6)

    out[:-1, 0] = _clipped_zscore(cos_mid)
    out[:-1, 1] = _clipped_zscore(ratio_mid)
    if mode == constants.GROUNDING_SHUFFLE and n_steps > 1:
        rng = np.random.default_rng(int(corruption_seed))
        perm = rng.permutation(n_steps)
        out[:, :2] = out[perm, :2].copy()
    return out


def compute_future_rhythm_lookahead_features(
    delta_beat_prev: np.ndarray,
    delta_beat_next: np.ndarray,
) -> np.ndarray:
    """Compute 8 onset-only future/local rhythm lookahead features (zero labels).

    Features per step ``t in 0..N-1`` (``FUTURE_RHYTHM_LOOKAHEAD_DIM = 8``):
      0. ``dt_next_3``: ``log1p(delta_beat_next[t + 3]) / log1p(MAX_DELTA_BEATS)``
      1. ``dt_next_4``: ``log1p(delta_beat_next[t + 4]) / log1p(MAX_DELTA_BEATS)``
      2. ``max_dt_ahead_4``: max ``dt_next[t..t+3]`` over valid gaps ``< N - 1``
      3. ``min_dt_ahead_4``: min ``dt_next[t..t+3]`` over valid gaps ``< N - 1``
      4. ``stream_len_ahead_8``: consecutive ``0 < dt_next <= 0.26`` steps ``/ 8.0``
      5. ``stream_len_behind_8``: consecutive ``0 < dt_prev <= 0.26`` steps ``/ 8.0``
      6. ``exiting_fast_to_gap``: ``1.0`` iff ``0 < dt_prev[t] <= 0.26 < dt_next[t]``
      7. ``entering_fast_from_gap``: ``1.0`` iff ``(t == 0 or dt_prev[t] > 0.26)``
         and ``0 < dt_next[t] <= 0.26``

    Args:
        delta_beat_prev: Beat gap since previous step, shape ``(N,)``.
        delta_beat_next: Beat gap to next step, shape ``(N,)``.

    Returns:
        Float32 array of shape ``(N, constants.FUTURE_RHYTHM_LOOKAHEAD_DIM)``.
    """
    dp = np.asarray(delta_beat_prev, dtype=np.float32).reshape(-1)
    dn = np.asarray(delta_beat_next, dtype=np.float32).reshape(-1)
    n_steps = int(dn.shape[0])
    out = np.zeros((n_steps, FUTURE_RHYTHM_LOOKAHEAD_DIM), dtype=np.float32)
    if n_steps == 0:
        return out

    denom = float(np.log1p(constants.MAX_DELTA_BEATS))
    dn_scaled = (np.log1p(np.clip(dn, 0.0, constants.MAX_DELTA_BEATS)) / denom).astype(
        np.float32
    )
    if n_steps > 3:
        out[:-3, 0] = dn_scaled[3:]
    if n_steps > 4:
        out[:-4, 1] = dn_scaled[4:]

    idx = np.arange(n_steps, dtype=np.int64)
    has_gap = idx < (n_steps - 1)
    max_ahead = np.zeros((n_steps,), dtype=np.float32)
    min_ahead = np.full((n_steps,), 2.0, dtype=np.float32)
    any_gap = np.zeros((n_steps,), dtype=bool)
    for k in range(4):
        if k >= n_steps:
            break
        valid_k = np.zeros((n_steps,), dtype=bool)
        val_k = np.zeros((n_steps,), dtype=np.float32)
        valid_k[: n_steps - k] = has_gap[k:]
        val_k[: n_steps - k] = dn_scaled[k:]
        any_gap |= valid_k
        max_ahead = np.maximum(max_ahead, np.where(valid_k, val_k, 0.0))
        min_ahead = np.minimum(min_ahead, np.where(valid_k, val_k, 2.0))
    out[:, 2] = max_ahead
    out[:, 3] = np.where(any_gap, min_ahead, 0.0)

    fast_ahead = has_gap & (dn > 0.0) & (dn <= 0.26)
    still_a = np.ones((n_steps,), dtype=bool)
    cnt_a = np.zeros((n_steps,), dtype=np.float32)
    for k in range(8):
        if k >= n_steps:
            break
        cur = np.zeros((n_steps,), dtype=bool)
        cur[: n_steps - k] = fast_ahead[k:]
        still_a &= cur
        cnt_a += still_a.astype(np.float32)
    out[:, 4] = cnt_a * (1.0 / 8.0)

    fast_behind = (idx > 0) & (dp > 0.0) & (dp <= 0.26)
    still_b = np.ones((n_steps,), dtype=bool)
    cnt_b = np.zeros((n_steps,), dtype=np.float32)
    for k in range(8):
        if k >= n_steps:
            break
        cur = np.zeros((n_steps,), dtype=bool)
        cur[k:] = fast_behind[: n_steps - k]
        still_b &= cur
        cnt_b += still_b.astype(np.float32)
    out[:, 5] = cnt_b * (1.0 / 8.0)

    out[:, 6] = (fast_behind & has_gap & (dn > 0.26)).astype(np.float32)
    out[:, 7] = (((idx == 0) | (dp > 0.26)) & fast_ahead).astype(np.float32)
    return out


def update_consec_du(prev_count: int, code: int) -> int:
    """Return uncapped causal trailing single D/U count after emitting ``code``."""
    c = int(code)
    if 0 <= c < constants.N_ARROW_CLASSES:
        tr = int(_DU_STEP_TRANSITION[c])
        if tr > 0:
            return int(prev_count) + 1
        if tr < 0:
            return 0
    return int(prev_count)


def _causal_consec_du_counts(
    codes: np.ndarray | Sequence[int],
    n_steps: int,
) -> np.ndarray:
    """Compute strictly causal capped trailing single D/U counts before each step.

    Args:
        codes: Arrow code history covering at least ``0..n_steps-1`` (only
            indices ``< s`` are read to produce ``out[s]``).
        n_steps: Number of step entries to produce.

    Returns:
        Int64 array of shape ``(n_steps,)`` containing ``min(consec_du[s], 3)``.
    """
    out = np.zeros((n_steps,), dtype=np.int64)
    cur = 0
    n_codes = len(codes)
    for s in range(n_steps):
        out[s] = cur if cur < 3 else 3
        if s + 1 >= n_steps or s >= n_codes:
            break
        c = int(codes[s])
        if 0 <= c < constants.N_ARROW_CLASSES:
            tr = int(_DU_STEP_TRANSITION[c])
            if tr > 0:
                cur += 1
            elif tr < 0:
                cur = 0
    return out


def _resolve_m_star_step(
    past_arrow_codes: np.ndarray | Sequence[int],
    t_prev: int,
    j_prev: int,
) -> int:
    """Resolve Klein-4 symmetry ``m_star`` aligning step ``j_prev`` to ``t_prev``.

    Args:
        past_arrow_codes: Causal arrow code sequence up to ``t_prev``.
        t_prev: Anchor step index ``t - 1``.
        j_prev: Matched motif index for step ``t - 1``.

    Returns:
        Klein-4 mirror mode ``m_star`` in ``0..3`` (``0`` if no exact K4 match).
    """
    pt1 = int(past_arrow_codes[t_prev])
    pj1 = int(past_arrow_codes[j_prev])
    if t_prev >= 1 and j_prev >= 1:
        pt2 = int(past_arrow_codes[t_prev - 1])
        pj2 = int(past_arrow_codes[j_prev - 1])
        for m in range(4):
            if pt1 == int(constants.MIRROR_TABLES[m, pj1]) and pt2 == int(
                constants.MIRROR_TABLES[m, pj2]
            ):
                return m
    for m in range(4):
        if pt1 == int(constants.MIRROR_TABLES[m, pj1]):
            return m
    return 0


def _resolve_m_star_seq(
    codes: np.ndarray,
    t_prev: np.ndarray,
    j_prev: np.ndarray,
    valid: np.ndarray,
) -> np.ndarray:
    """Vectorized Klein-4 alignment ``m_star`` for continuation pairs.

    Matches :func:`_resolve_m_star_step` bit-for-bit over ``(N, S)``.

    Args:
        codes: Int64 chart arrow codes ``(N,)``.
        t_prev: Safe anchor indices ``t - 1`` broadcastable to ``valid``.
        j_prev: Safe matched motif indices ``(N, S)``.
        valid: Boolean validity mask ``(N, S)``.

    Returns:
        Int64 array of ``m_star`` values in ``0..3`` of shape ``valid.shape``.
    """
    m_star = np.zeros(valid.shape, dtype=np.int64)
    matched = np.zeros(valid.shape, dtype=bool)
    both_prev = valid & (t_prev >= 1) & (j_prev >= 1)
    safe_tp = np.where(valid, t_prev, 0)
    safe_jp = np.where(valid, j_prev, 0)
    pt1 = codes[safe_tp]
    pj1 = codes[safe_jp]

    if np.any(both_prev):
        safe_tp2 = np.where(both_prev, t_prev - 1, 0)
        safe_jp2 = np.where(both_prev, j_prev - 1, 0)
        pt2 = codes[safe_tp2]
        pj2 = codes[safe_jp2]
        for m in (3, 2, 1, 0):
            hit = (
                both_prev
                & (pt1 == constants.MIRROR_TABLES[m, pj1])
                & (pt2 == constants.MIRROR_TABLES[m, pj2])
            )
            m_star = np.where(hit, m, m_star)
            matched = matched | hit

    rem = valid & (~matched)
    if np.any(rem):
        for m in (3, 2, 1, 0):
            hit = rem & (pt1 == constants.MIRROR_TABLES[m, pj1])
            m_star = np.where(hit, m, m_star)
    return m_star


def _fill_v3_candidate_row(
    cand_feats: np.ndarray,
    cand_targets: np.ndarray,
    cand_valid: np.ndarray,
    slot: int,
    *,
    t_idx: int,
    j_cand: int,
    sim_val: float,
    lag_val: float,
    rank_val: float,
    past_arrow_codes: np.ndarray | Sequence[int],
    n_past: int,
    min_sim: float,
    align_m: int = 0,
    consec_du: np.ndarray | Sequence[int] | None = None,
    beats: np.ndarray | Sequence[float] | None = None,
) -> None:
    """Populate one Motif v3 candidate slot for step ``t_idx``.

    Args:
        cand_feats: Target feature matrix ``(K_tot, D_cand)`` modified in place.
        cand_targets: Target K4 matrix ``(K_tot, 4)`` modified in place.
        cand_valid: Target boolean mask ``(K_tot,)`` modified in place.
        slot: Candidate row index to write.
        t_idx: Current step index ``t``.
        j_cand: Strictly causal candidate index ``< min(t_idx, n_past)``.
        sim_val: Raw motif cosine similarity.
        lag_val: Beat lag scalar.
        rank_val: Normalized candidate rank feature.
        past_arrow_codes: Causal arrow sequence covering ``[0 .. t_idx - 1]``.
        n_past: Length of ``past_arrow_codes``.
        min_sim: Similarity floor used to normalize ``sim_scaled``.
        align_m: Klein-4 alignment transform applied to candidate arrows.
        consec_du: Optional causal capped trailing single D/U counts ``[0..t_idx]``.
        beats: Optional step beat positions for exact ``same_bar_phase``.
    """
    cand_valid[slot] = True
    code_j = int(constants.MIRROR_TABLES[align_m, int(past_arrow_codes[j_cand])])
    cand_targets[slot] = constants.MIRROR_TABLES[:, code_j]
    cand_feats[slot, 0] = 1.0
    cand_feats[slot, 1] = _scale_sim(sim_val, min_sim)
    cand_feats[slot, 2] = _scale_lag(lag_val)
    cand_feats[slot, 3] = rank_val

    for off_idx, offset in enumerate((1, 2, 3)):
        if t_idx >= offset and j_cand >= offset and (t_idx - offset) < n_past:
            pt = int(past_arrow_codes[t_idx - offset])
            pj = int(
                constants.MIRROR_TABLES[align_m, int(past_arrow_codes[j_cand - offset])]
            )
            cand_feats[slot, 4 + off_idx] = 1.0
            base = 7 + off_idx * 4
            for m in range(4):
                if pt == int(constants.MIRROR_TABLES[m, pj]):
                    cand_feats[slot, base + m] = 1.0
            if int(constants.ARROW_TO_NOTE_KIND[pt]) == int(
                constants.ARROW_TO_NOTE_KIND[pj]
            ):
                cand_feats[slot, 19 + off_idx] = 1.0

    cand_feats[slot, 22:38] = constants.BAG_OF_ARROWS_TABLE[code_j, :16]
    if (j_cand + 1) < t_idx and (j_cand + 1) < n_past:
        code_j_next = int(
            constants.MIRROR_TABLES[align_m, int(past_arrow_codes[j_cand + 1])]
        )
        cand_feats[slot, 38] = 1.0
        cand_feats[slot, 39:55] = constants.BAG_OF_ARROWS_TABLE[code_j_next, :16]

    if cand_feats.shape[1] >= MOTIF_V3_CAND_PLUS_DIM:
        p12 = any(
            cand_feats[slot, 7 + m] > 0.5 and cand_feats[slot, 11 + m] > 0.5
            for m in range(4)
        )
        p123 = p12 and any(
            cand_feats[slot, 7 + m] > 0.5
            and cand_feats[slot, 11 + m] > 0.5
            and cand_feats[slot, 15 + m] > 0.5
            for m in range(4)
        )
        cand_feats[slot, 55] = 1.0 if p12 else 0.0
        cand_feats[slot, 56] = 1.0 if p123 else 0.0
        if consec_du is not None and t_idx < len(consec_du) and j_cand < len(consec_du):
            cand_feats[slot, 57] = (
                1.0 if int(consec_du[t_idx]) == int(consec_du[j_cand]) else 0.0
            )
        if beats is not None and t_idx < len(beats) and j_cand < len(beats):
            b_diff = abs((float(beats[t_idx]) % 4.0) - (float(beats[j_cand]) % 4.0))
        else:
            b_diff = float(max(0.0, lag_val)) % 4.0
        cand_feats[slot, 58] = 1.0 if min(b_diff, 4.0 - b_diff) <= 0.125 else 0.0


def _fill_v3_candidates_vectorized(
    codes: np.ndarray,
    idx: np.ndarray,
    j_mat: np.ndarray,
    sim_mat: np.ndarray,
    lag_mat: np.ndarray,
    valid_mat: np.ndarray,
    rank_vals: np.ndarray,
    *,
    min_sim: float,
    align_m: int | np.ndarray = 0,
    include_rhythm_context: bool = False,
    consec_du: np.ndarray | None = None,
    beats: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build ``(N, M, D_cand)`` Motif v3 candidate features and K4 targets.

    Args:
        codes: Int64 chart arrow codes ``(N,)``.
        idx: Column vector ``arange(N)[:, None]``.
        j_mat: Candidate step indices ``(N, M)``.
        sim_mat: Raw candidate cosine similarities ``(N, M)``.
        lag_mat: Candidate beat lags ``(N, M)``.
        valid_mat: Strictly causal candidate validity mask ``(N, M)``.
        rank_vals: Broadcastable rank feature array ``(1, M)``.
        min_sim: Similarity floor used to normalize ``sim_scaled``.
        align_m: Scalar ``0`` or ``(N, M)`` Klein-4 alignment mode array.
        include_rhythm_context: Append 4 causal copy-trap gating cues (55 -> 59 dims).
        consec_du: Optional causal capped trailing single D/U counts ``(N,)``.
        beats: Optional step beat positions ``(N,)`` for exact ``same_bar_phase``.

    Returns:
        Tuple ``(cand_feats, cand_targets, cand_valid)`` with shapes
        ``(N, M, D_cand)``, ``(N, M, 4)``, and ``(N, M)``.
    """
    n_steps, m_slots = j_mat.shape
    cand_dim = MOTIF_V3_CAND_PLUS_DIM if include_rhythm_context else MOTIF_V3_CAND_DIM
    cand_feats = np.zeros((n_steps, m_slots, cand_dim), dtype=np.float32)
    cand_targets = np.zeros((n_steps, m_slots, 4), dtype=np.int64)
    cand_valid = valid_mat.copy()
    if not np.any(valid_mat):
        return cand_feats, cand_targets, cand_valid

    safe_j = np.where(valid_mat, j_mat, 0)
    code_j = constants.MIRROR_TABLES[align_m, codes[safe_j]]
    k4_targets = constants.MIRROR_TABLES[:, code_j].transpose(1, 2, 0)
    cand_targets[:] = np.where(valid_mat[..., np.newaxis], k4_targets, 0)

    denom = max(1.0 - float(min_sim), 1e-6)
    sim_scaled = np.clip((sim_mat - float(min_sim)) / denom, 0.0, 1.0).astype(
        np.float32
    )
    lag_scaled = np.clip(
        np.log1p(np.maximum(0.0, lag_mat)) / np.log1p(256.0), 0.0, 1.0
    ).astype(np.float32)

    cand_feats[..., 0] = valid_mat.astype(np.float32)
    cand_feats[..., 1] = np.where(valid_mat, sim_scaled, 0.0)
    cand_feats[..., 2] = np.where(valid_mat, lag_scaled, 0.0)
    cand_feats[..., 3] = np.where(valid_mat, rank_vals, 0.0)

    for off_idx, offset in enumerate((1, 2, 3)):
        can_po = valid_mat & (idx >= offset) & (j_mat >= offset)
        if not np.any(can_po):
            continue
        safe_t = np.maximum(idx - offset, 0)
        safe_jp = np.where(can_po, j_mat - offset, 0)
        pt = codes[safe_t]
        pj = constants.MIRROR_TABLES[align_m, codes[safe_jp]]
        cand_feats[..., 4 + off_idx] = can_po.astype(np.float32)
        base = 7 + off_idx * 4
        for m in range(4):
            match_m = can_po & (pt == constants.MIRROR_TABLES[m, pj])
            cand_feats[..., base + m] = match_m.astype(np.float32)
        same_k = can_po & (
            constants.ARROW_TO_NOTE_KIND[pt] == constants.ARROW_TO_NOTE_KIND[pj]
        )
        cand_feats[..., 19 + off_idx] = same_k.astype(np.float32)

    bag_j = constants.BAG_OF_ARROWS_TABLE[code_j, :16]
    cand_feats[..., 22:38] = np.where(valid_mat[..., np.newaxis], bag_j, 0.0)

    has_next = valid_mat & ((j_mat + 1) < idx)
    if np.any(has_next):
        safe_j_next = np.where(has_next, j_mat + 1, 0)
        code_j_next = constants.MIRROR_TABLES[align_m, codes[safe_j_next]]
        bag_j_next = constants.BAG_OF_ARROWS_TABLE[code_j_next, :16]
        cand_feats[..., 38] = has_next.astype(np.float32)
        cand_feats[..., 39:55] = np.where(has_next[..., np.newaxis], bag_j_next, 0.0)

    if include_rhythm_context:
        p1_m = cand_feats[..., 7:11] > 0.5
        p2_m = cand_feats[..., 11:15] > 0.5
        p3_m = cand_feats[..., 15:19] > 0.5
        p12 = np.any(p1_m & p2_m, axis=-1)
        p123 = np.any(p1_m & p2_m & p3_m, axis=-1)
        cand_feats[..., 55] = (valid_mat & p12).astype(np.float32)
        cand_feats[..., 56] = (valid_mat & p123).astype(np.float32)
        if consec_du is not None:
            cand_feats[..., 57] = (
                valid_mat & (consec_du[idx] == consec_du[safe_j])
            ).astype(np.float32)
        if beats is not None:
            bar_phase = np.mod(beats, 4.0)
            b_diff = np.abs(bar_phase[idx] - bar_phase[safe_j])
        else:
            b_diff = np.mod(np.maximum(0.0, lag_mat), 4.0)
        cand_feats[..., 58] = (
            valid_mat & (np.minimum(b_diff, 4.0 - b_diff) <= 0.125)
        ).astype(np.float32)

    return cand_feats, cand_targets, cand_valid


def motif_v3_candidates_for_step(
    t_idx: int,
    past_arrow_codes: np.ndarray | Sequence[int],
    motif_index: CausalMotifIndex,
    *,
    min_sim: float = DEFAULT_MOTIF_MIN_SIM,
    include_prev_cont: bool = False,
    include_rhythm_context: bool = False,
    beats: np.ndarray | Sequence[float] | None = None,
    consec_du: np.ndarray | Sequence[int] | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build all-``K`` causal Motif v3 candidate features and K4 copy targets.

    Features per candidate ``k in 0..K_tot-1`` (``55`` or ``59`` dims):
      - ``[0]``: ``cand_valid`` (``1.0`` iff strictly causal)
      - ``[1]``: ``sim_scaled``
      - ``[2]``: ``lag_scaled``
      - ``[3]``: ``rank_score = 1.0 - k / K`` (or ``-0.5 * (r + 1)`` for ``prev_cont``)
      - ``[4:7]``: ``[has_prev1, has_prev2, has_prev3]``
      - ``[7:11]``: ``prev1`` Klein-4 alignment masks for ``m in 0..3``
      - ``[11:15]``: ``prev2`` Klein-4 alignment masks for ``m in 0..3``
      - ``[15:19]``: ``prev3`` Klein-4 alignment masks for ``m in 0..3``
      - ``[19:22]``: ``[prev1_same_kind, prev2_same_kind, prev3_same_kind]``
      - ``[22:38]``: 16-dim bag-of-arrows for candidate arrow (``m_star``-aligned
        for ``prev_cont`` slots)
      - ``[38]``: ``has_next`` (``1.0`` iff ``j + 1 < t_idx`` — strictly causal!)
      - ``[39:55]``: 16-dim bag-of-arrows for ``arrow[j + 1]`` when ``j + 1 < t_idx``
      - Optional ``[55:59]`` (``include_rhythm_context=True``):
        ``[p12_same_m, p123_same_m, consec_du_match, same_bar_phase]``

    When ``include_prev_cont=True``, appends ``MOTIF_V3_PREV_CONT_SLOTS`` (2)
    sequential continuation rows ``j_{t-1} + 1`` from step ``t - 1``'s top-2
    candidates, Klein-4 aligned by ``t - 1``'s ``m_star`` and strictly masked
    unless ``t >= 2`` and ``0 <= j_prev < t - 1`` (so ``j_prev + 1 < t``).

    Args:
        t_idx: Current step index ``t``.
        past_arrow_codes: Previously placed/generated arrow codes covering
            ``[0 .. t_idx - 1]``.
        motif_index: Precomputed :class:`CausalMotifIndex` for this chart.
        min_sim: Similarity floor used to normalize ``sim_scaled``.
        include_prev_cont: Append top-2 ``j_{t-1} + 1`` continuation rows.
        include_rhythm_context: Append 4 causal copy-trap gating cues (55 -> 59 dims).
        beats: Optional step beat positions for exact ``same_bar_phase``.

    Returns:
        Tuple ``(cand_feats, cand_targets, cand_valid)`` with shapes
        ``(K_tot, D_cand)`` float32, ``(K_tot, 4)`` int64, and ``(K_tot,)`` bool.
    """
    cand_idx_all, cand_sim_all, cand_lag_all = _candidate_tables(motif_index)
    k_cap = int(cand_idx_all.shape[1])
    n_cont = constants.MOTIF_V3_PREV_CONT_SLOTS if include_prev_cont else 0
    total_k = k_cap + n_cont
    cand_dim = MOTIF_V3_CAND_PLUS_DIM if include_rhythm_context else MOTIF_V3_CAND_DIM
    cand_feats = np.zeros((total_k, cand_dim), dtype=np.float32)
    cand_targets = np.zeros((total_k, 4), dtype=np.int64)
    cand_valid = np.zeros((total_k,), dtype=bool)
    n_past = len(past_arrow_codes)
    if t_idx <= 0 or n_past <= 0:
        return cand_feats, cand_targets, cand_valid

    if not include_rhythm_context:
        resolved_consec_du: np.ndarray | Sequence[int] | None = None
    elif consec_du is not None:
        resolved_consec_du = consec_du
    else:
        resolved_consec_du = _causal_consec_du_counts(
            past_arrow_codes, min(t_idx, n_past) + 1
        )

    for k in range(k_cap):
        jk = int(cand_idx_all[t_idx, k])
        if jk < 0 or jk >= t_idx or jk >= n_past:
            continue
        _fill_v3_candidate_row(
            cand_feats,
            cand_targets,
            cand_valid,
            k,
            t_idx=t_idx,
            j_cand=jk,
            sim_val=float(cand_sim_all[t_idx, k]),
            lag_val=float(cand_lag_all[t_idx, k]),
            rank_val=1.0 - float(k) / float(max(1, k_cap)),
            past_arrow_codes=past_arrow_codes,
            n_past=n_past,
            min_sim=min_sim,
            align_m=0,
            consec_du=resolved_consec_du,
            beats=beats,
        )

    if include_prev_cont and t_idx >= 2 and (t_idx - 1) < n_past:
        slots = min(constants.MOTIF_V3_PREV_CONT_SLOTS, k_cap)
        for r in range(slots):
            j_prev = int(cand_idx_all[t_idx - 1, r])
            if j_prev < 0 or j_prev >= (t_idx - 1) or (j_prev + 1) >= n_past:
                continue
            m_star = _resolve_m_star_step(past_arrow_codes, t_idx - 1, j_prev)
            _fill_v3_candidate_row(
                cand_feats,
                cand_targets,
                cand_valid,
                k_cap + r,
                t_idx=t_idx,
                j_cand=j_prev + 1,
                sim_val=float(cand_sim_all[t_idx - 1, r]),
                lag_val=float(cand_lag_all[t_idx - 1, r]),
                rank_val=-0.5 * float(r + 1),
                past_arrow_codes=past_arrow_codes,
                n_past=n_past,
                min_sim=min_sim,
                align_m=m_star,
                consec_du=resolved_consec_du,
                beats=beats,
            )

    return cand_feats, cand_targets, cand_valid


def compute_motif_v3_candidates_sequence(
    arrow_codes: np.ndarray,
    motif_index: CausalMotifIndex,
    *,
    min_sim: float = DEFAULT_MOTIF_MIN_SIM,
    include_prev_cont: bool = False,
    include_rhythm_context: bool = False,
    beats: np.ndarray | Sequence[float] | None = None,
    consec_du: np.ndarray | Sequence[int] | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Vectorized all-``K`` causal Motif v3 candidate features and K4 targets.

    Produces bit-exact outputs to calling :func:`motif_v3_candidates_for_step`
    across ``t = 0 .. N - 1``.

    Args:
        arrow_codes: Int64 chart arrow sequence of shape ``(N,)`` (already
            mirrored if training with mirror augmentation).
        motif_index: Precomputed :class:`CausalMotifIndex` for this chart.
        min_sim: Similarity floor used to normalize ``sim_scaled``.
        include_prev_cont: Append top-2 ``j_{t-1} + 1`` continuation rows.
        include_rhythm_context: Append 4 causal copy-trap gating cues (55 -> 59 dims).
        beats: Optional step beat positions ``(N,)`` for exact ``same_bar_phase``.

    Returns:
        Tuple ``(cand_feats, cand_targets, cand_valid)`` with shapes
        ``(N, K_tot, D_cand)`` float32, ``(N, K_tot, 4)`` int64, and ``(N, K_tot)`` bool.
    """
    codes = np.asarray(arrow_codes, dtype=np.int64).reshape(-1)
    n_steps = int(codes.shape[0])
    c_idx, c_sim, c_lag = _candidate_tables(motif_index)
    k_cap = int(c_idx.shape[1])
    n_cont = constants.MOTIF_V3_PREV_CONT_SLOTS if include_prev_cont else 0
    total_k = k_cap + n_cont
    cand_dim = MOTIF_V3_CAND_PLUS_DIM if include_rhythm_context else MOTIF_V3_CAND_DIM

    if n_steps <= 1:
        return (
            np.zeros((n_steps, total_k, cand_dim), dtype=np.float32),
            np.zeros((n_steps, total_k, 4), dtype=np.int64),
            np.zeros((n_steps, total_k), dtype=bool),
        )

    beat_arr = (
        np.asarray(beats, dtype=np.float64).reshape(-1) if beats is not None else None
    )
    consec_du = (
        _causal_consec_du_counts(codes, n_steps) if include_rhythm_context else None
    )

    idx = np.arange(n_steps, dtype=np.int64)[:, np.newaxis]
    valid = (c_idx >= 0) & (c_idx < idx)
    rank_vals = (1.0 - np.arange(k_cap, dtype=np.float32) / float(max(1, k_cap)))[
        np.newaxis, :
    ]
    base_feats, base_targets, base_valid = _fill_v3_candidates_vectorized(
        codes,
        idx,
        c_idx,
        c_sim,
        c_lag,
        valid,
        rank_vals,
        min_sim=min_sim,
        align_m=0,
        include_rhythm_context=include_rhythm_context,
        consec_du=consec_du,
        beats=beat_arr,
    )
    if not include_prev_cont:
        return base_feats, base_targets, base_valid

    cand_feats = np.zeros((n_steps, total_k, cand_dim), dtype=np.float32)
    cand_targets = np.zeros((n_steps, total_k, 4), dtype=np.int64)
    cand_valid = np.zeros((n_steps, total_k), dtype=bool)
    cand_feats[:, :k_cap] = base_feats
    cand_targets[:, :k_cap] = base_targets
    cand_valid[:, :k_cap] = base_valid

    slots = min(constants.MOTIF_V3_PREV_CONT_SLOTS, k_cap)
    if n_steps > 2 and slots > 0:
        prev_t = np.maximum(idx - 1, 0)
        j_prev = np.where(idx >= 2, c_idx[prev_t[:, 0], :slots], -1)
        s_prev = np.where(idx >= 2, c_sim[prev_t[:, 0], :slots], 0.0)
        l_prev = np.where(idx >= 2, c_lag[prev_t[:, 0], :slots], 0.0)
        cont_valid = (idx >= 2) & (j_prev >= 0) & (j_prev < (idx - 1))
        if np.any(cont_valid):
            m_star = _resolve_m_star_seq(codes, prev_t, j_prev, cont_valid)
            cont_ranks = (-0.5 * (np.arange(slots, dtype=np.float32) + 1.0))[
                np.newaxis, :
            ]
            c_feats, c_targets, c_valid_out = _fill_v3_candidates_vectorized(
                codes,
                idx,
                j_prev + 1,
                s_prev,
                l_prev,
                cont_valid,
                cont_ranks,
                min_sim=min_sim,
                align_m=m_star,
                include_rhythm_context=include_rhythm_context,
                consec_du=consec_du,
                beats=beat_arr,
            )
            cand_feats[:, k_cap : k_cap + slots] = c_feats
            cand_targets[:, k_cap : k_cap + slots] = c_targets
            cand_valid[:, k_cap : k_cap + slots] = c_valid_out

    return cand_feats, cand_targets, cand_valid
