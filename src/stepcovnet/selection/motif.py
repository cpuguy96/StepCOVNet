"""Causal phrase-MERT motif retrieval and MERT-native onset-accent features."""

from __future__ import annotations

import dataclasses
from collections.abc import Sequence

import numpy as np

from stepcovnet.selection import constants

MERT_ACCENT_DIM = constants.MERT_ACCENT_DIM
MOTIF_FEATURE_DIM = constants.MOTIF_FEATURE_DIM
DEFAULT_MOTIF_MIN_LAG_BEATS = 4.0
DEFAULT_MOTIF_MIN_SIM = 0.75
_MOTIF_PHASE_TOL = 0.05
_MOTIF_RHYTHM_TOL = 0.10
_MOTIF_BEAT_OFFSETS = (-2.0, -1.0, 0.0, 1.0, 2.0)
_ACCENT_Z_CLIP = 4.0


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
    """

    match_idx: np.ndarray
    match_sim: np.ndarray
    match_beat_lag: np.ndarray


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
    hop_sec: float = constants.MEL_HOP_SEC,
    audio_corruption: str = constants.GROUNDING_NONE,
    corruption_seed: int = 0,
) -> CausalMotifIndex:
    """Find best strictly earlier phrase-MERT + rhythm-matched step ``t' < t``.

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
        hop_sec: Frame hop in seconds (default ``0.01`` = 100 Hz).
        audio_corruption: ``"none"``, ``"shuffle"``, or ``"zeros"``.
        corruption_seed: Deterministic RNG seed when ``audio_corruption="shuffle"``.

    Returns:
        :class:`CausalMotifIndex` with length ``N`` arrays.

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
    empty = CausalMotifIndex(
        match_idx=np.full((n_steps,), -1, dtype=np.int64),
        match_sim=np.zeros((n_steps,), dtype=np.float32),
        match_beat_lag=np.zeros((n_steps,), dtype=np.float32),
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
    valid = (idx[np.newaxis, :] < idx[:, np.newaxis]) & (
        beat_diff >= float(min_lag_beats)
    )
    valid &= (
        _circular_phase_diff(bp[:, np.newaxis], bp[np.newaxis, :]) <= _MOTIF_PHASE_TOL
    )
    valid &= np.abs(dp[:, np.newaxis] - dp[np.newaxis, :]) <= _MOTIF_RHYTHM_TOL
    valid &= np.abs(dn[:, np.newaxis] - dn[np.newaxis, :]) <= _MOTIF_RHYTHM_TOL

    masked_sim = np.where(valid, sim_mat, -2.0)
    best_j = np.argmax(masked_sim, axis=1)
    best_sim = masked_sim[idx, best_j]
    has_match = np.any(valid, axis=1) & (best_sim >= float(min_sim))

    match_idx = np.where(has_match, best_j, -1).astype(np.int64)
    match_sim = np.where(has_match, np.clip(best_sim, 0.0, 1.0), 0.0).astype(np.float32)
    safe_j = np.maximum(match_idx, 0)
    raw_lag = np.maximum(beats_arr - beats_arr[safe_j], 0.0)
    match_beat_lag = np.where(has_match, raw_lag, 0.0).astype(np.float32)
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


def motif_features_for_step(
    t_idx: int,
    past_arrow_codes: np.ndarray | Sequence[int],
    motif_index: CausalMotifIndex,
    *,
    min_sim: float = DEFAULT_MOTIF_MIN_SIM,
) -> np.ndarray:
    """Build the causal 40-dim motif feature vector for step ``t_idx``.

    Layout (40 float32 scalars):
      - ``[0:3]``: ``[has_match, sim_scaled, log_beat_lag]``
      - ``[3:19]``: 16-dim bag-of-arrows for ``past_arrow_codes[j]``
      - ``[19:35]``: 16-dim bag-of-arrows for ``mirror_LR(past_arrow_codes[j])``
      - ``[35:40]``: previous-step alignment flags ``(t-1 vs j-1)``:
        ``[exact, lr_mirror, du_mirror, rot180_mirror, same_note_kind]``

    Args:
        t_idx: Target step index ``t``.
        past_arrow_codes: Previously placed/generated arrow codes covering at
            least ``[0 .. t_idx - 1]``.
        motif_index: Precomputed :class:`CausalMotifIndex` for this chart.
        min_sim: Similarity floor used to normalize ``sim_scaled``.

    Returns:
        Float32 array of shape ``(MOTIF_FEATURE_DIM,)``.
    """
    out = np.zeros((MOTIF_FEATURE_DIM,), dtype=np.float32)
    j = int(motif_index.match_idx[t_idx])
    if j < 0 or j >= t_idx or j >= len(past_arrow_codes):
        return out

    code_j = int(past_arrow_codes[j])
    lr_code_j = int(constants.MIRROR_TABLES[1, code_j])

    out[0] = 1.0
    out[1] = _scale_sim(float(motif_index.match_sim[t_idx]), min_sim)
    out[2] = _scale_lag(float(motif_index.match_beat_lag[t_idx]))
    out[3:19] = constants.BAG_OF_ARROWS_TABLE[code_j, :16]
    out[19:35] = constants.BAG_OF_ARROWS_TABLE[lr_code_j, :16]

    if t_idx >= 1 and j >= 1 and (t_idx - 1) < len(past_arrow_codes):
        prev_t = int(past_arrow_codes[t_idx - 1])
        prev_j = int(past_arrow_codes[j - 1])
        out[35] = 1.0 if prev_t == prev_j else 0.0
        out[36] = 1.0 if prev_t == int(constants.MIRROR_TABLES[1, prev_j]) else 0.0
        out[37] = 1.0 if prev_t == int(constants.MIRROR_TABLES[2, prev_j]) else 0.0
        out[38] = 1.0 if prev_t == int(constants.MIRROR_TABLES[3, prev_j]) else 0.0
        out[39] = (
            1.0
            if int(constants.ARROW_TO_NOTE_KIND[prev_t])
            == int(constants.ARROW_TO_NOTE_KIND[prev_j])
            else 0.0
        )
    return out


def compute_motif_features_sequence(
    arrow_codes: np.ndarray,
    motif_index: CausalMotifIndex,
    *,
    min_sim: float = DEFAULT_MOTIF_MIN_SIM,
) -> np.ndarray:
    """Vectorized causal ``(N, 40)`` motif features for teacher-forced training/eval.

    Produces bit-exact outputs to calling :func:`motif_features_for_step` across
    ``t = 0 .. N - 1``. Because ``arrow_codes`` should already have any mirror
    augmentation applied and the 4-way mirror group is Abelian, the resulting
    features are strictly mirror-equivariant.

    Args:
        arrow_codes: Int64 chart arrow sequence of shape ``(N,)`` (already
            mirrored if training with mirror augmentation).
        motif_index: Precomputed :class:`CausalMotifIndex` for this chart.
        min_sim: Similarity floor used to normalize ``sim_scaled``.

    Returns:
        Float32 array of shape ``(N, MOTIF_FEATURE_DIM)``.
    """
    codes = np.asarray(arrow_codes, dtype=np.int64).reshape(-1)
    n_steps = int(codes.shape[0])
    out = np.zeros((n_steps, MOTIF_FEATURE_DIM), dtype=np.float32)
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
        prev_t = codes[pt_idx - 1]
        prev_j = codes[pj_idx - 1]
        out[pt_idx, 35] = (prev_t == prev_j).astype(np.float32)
        out[pt_idx, 36] = (prev_t == constants.MIRROR_TABLES[1, prev_j]).astype(
            np.float32
        )
        out[pt_idx, 37] = (prev_t == constants.MIRROR_TABLES[2, prev_j]).astype(
            np.float32
        )
        out[pt_idx, 38] = (prev_t == constants.MIRROR_TABLES[3, prev_j]).astype(
            np.float32
        )
        out[pt_idx, 39] = (
            constants.ARROW_TO_NOTE_KIND[prev_t] == constants.ARROW_TO_NOTE_KIND[prev_j]
        ).astype(np.float32)

    return out
