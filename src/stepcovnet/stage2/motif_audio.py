"""Causal audio-derived accent, sustain-to-next, and future rhythm features."""

from __future__ import annotations

import numpy as np

from stepcovnet.stage2 import constants, motif_local_sim

MERT_ACCENT_DIM = constants.MERT_ACCENT_DIM
SUSTAIN_TO_NEXT_DIM = constants.SUSTAIN_TO_NEXT_DIM
FUTURE_RHYTHM_LOOKAHEAD_DIM = constants.FUTURE_RHYTHM_LOOKAHEAD_DIM
CHROMA_CONTOUR_SIM_DIM = motif_local_sim.CHROMA_CONTOUR_SIM_DIM
DRUM_LOCAL_SIM_DIM = motif_local_sim.DRUM_LOCAL_SIM_DIM
LOCAL_AUDIO_SIM_DIM = motif_local_sim.LOCAL_AUDIO_SIM_DIM
compute_chroma_contour_sim_features = (
    motif_local_sim.compute_chroma_contour_sim_features
)
compute_drum_local_sim_features = motif_local_sim.compute_drum_local_sim_features
compute_local_audio_sim_features = motif_local_sim.compute_local_audio_sim_features
compute_post_means = motif_local_sim.compute_post_means
resolve_chroma_disk_cache_dir = motif_local_sim.resolve_chroma_disk_cache_dir
resolve_chroma_path = motif_local_sim.resolve_chroma_path
resolve_song_chroma = motif_local_sim.resolve_song_chroma
_ACCENT_Z_CLIP = 4.0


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


def compute_song_frame_norms(
    song_audio: np.ndarray,
    *,
    indices: np.ndarray | None = None,
    chunk_frames: int = 2048,
) -> np.ndarray:
    """Compute per-frame float32 L2 norms for ``song_audio`` in bounded memory.

    Args:
        song_audio: 100 Hz feature array ``(F, D)`` or ``(F, L, D)``.
        indices: Optional 1D integer frame indices to populate; when ``None``
            (or covering ``>= 60%`` of frames), computes all ``F`` frames
            sequentially in L3-sized chunks.
        chunk_frames: Maximum frames cast to ``float32`` per chunk.

    Returns:
        Float32 array of shape ``(F,)`` containing exact frame L2 norms at
        all requested frame indices.
    """
    n_frames = int(song_audio.shape[0])
    norms = np.empty((n_frames,), dtype=np.float32)
    if n_frames == 0:
        return norms
    step = max(1, int(chunk_frames))
    if indices is not None:
        u_idx = np.unique(np.asarray(indices, dtype=np.int64).reshape(-1))
        if u_idx.size == 0:
            return norms
        if u_idx.size < int(0.6 * n_frames):
            for start in range(0, int(u_idx.size), step):
                end = min(int(u_idx.size), start + step)
                sel = u_idx[start:end]
                chunk = np.asarray(song_audio[sel], dtype=np.float32).reshape(
                    end - start, -1
                )
                norms[sel] = np.linalg.norm(chunk, axis=-1)
            return norms
    for start in range(0, n_frames, step):
        end = min(n_frames, start + step)
        chunk = np.asarray(song_audio[start:end], dtype=np.float32).reshape(
            end - start, -1
        )
        norms[start:end] = np.linalg.norm(chunk, axis=-1)
    return norms


def compute_mert_accent_with_means(
    song_audio: np.ndarray | None,
    times_sec: np.ndarray,
    *,
    radius: int = constants.DDCL_AUDIO_RADIUS,
    hop_sec: float = constants.MEL_HOP_SEC,
    audio_corruption: str = constants.GROUNDING_NONE,
    corruption_seed: int = 0,
    precomputed_frame_norms: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray | None, np.ndarray | None]:
    """Compute 6 MERT-native accent scalars alongside ``(pre, post)`` window means.

    Args:
        song_audio: 100 Hz MERT feature array ``(F, D)`` or ``(F, L, D)``, or
            ``None`` (returns zeros).
        times_sec: Sorted step timestamps in seconds, shape ``(N,)``.
        radius: Frame radius around each step for pre/post attack windows.
        hop_sec: Frame hop in seconds (default ``0.01`` = 100 Hz).
        audio_corruption: ``"none"``, ``"shuffle"``, or ``"zeros"``.
        corruption_seed: Deterministic RNG seed when ``audio_corruption="shuffle"``.
        precomputed_frame_norms: Optional ``(F,)`` float32 frame L2 norms
            precomputed once per song to skip redundant ``2s`` baseline norming.

    Returns:
        Tuple ``(accent, pre, post)`` where ``accent`` has shape
        ``(N, MERT_ACCENT_DIM)`` and ``pre``/``post`` are ``(N, D_flat)``
        float32 means (or ``None`` when ``accent`` is trivially zeroed).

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
        return np.zeros((n_steps, MERT_ACCENT_DIM), dtype=np.float32), None, None

    n_frames = int(song_audio.shape[0])
    feat_dim = int(np.prod(song_audio.shape[1:])) if song_audio.ndim > 1 else 1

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
    # Gather & cast in L3-resident step chunks rather than full-chart/song float32.
    pre = np.empty((n_steps, feat_dim), dtype=np.float32)
    post = np.empty((n_steps, feat_dim), dtype=np.float32)
    mid = np.empty((n_steps, feat_dim), dtype=np.float32)
    step_chunk = 64
    win_len = 2 * r + 1
    for start in range(0, n_steps, step_chunk):
        end = min(n_steps, start + step_chunk)
        wins = np.asarray(song_audio[win_grid[start:end]], dtype=np.float32).reshape(
            end - start, win_len, feat_dim
        )
        pre[start:end] = wins[:, : r + 1, :].mean(axis=1)
        post[start:end] = wins[:, r:, :].mean(axis=1)
        mid[start:end] = wins.mean(axis=1)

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
    if precomputed_frame_norms is not None:
        pre2s_norms = precomputed_frame_norms[pre2s_grid]
        norm_contrast_2s = norm_mid - pre2s_norms.mean(axis=1)
    else:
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
    sus = np.empty((n_steps, feat_dim), dtype=np.float32)
    sus_chunk = 128
    for start in range(0, n_steps, sus_chunk):
        end = min(n_steps, start + sus_chunk)
        sus[start:end] = (
            np.asarray(song_audio[sus_grid[start:end]], dtype=np.float32)
            .reshape(end - start, len(sus_off), feat_dim)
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
    return out, pre, post


def compute_mert_accent_features(
    song_audio: np.ndarray | None,
    times_sec: np.ndarray,
    *,
    radius: int = constants.DDCL_AUDIO_RADIUS,
    hop_sec: float = constants.MEL_HOP_SEC,
    audio_corruption: str = constants.GROUNDING_NONE,
    corruption_seed: int = 0,
    precomputed_frame_norms: np.ndarray | None = None,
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
        precomputed_frame_norms: Optional ``(F,)`` float32 frame L2 norms
            precomputed once per song.

    Returns:
        Float32 array of shape ``(N, MERT_ACCENT_DIM)`` bounded in ``[-1, 1]``.

    Raises:
        ValueError: If ``audio_corruption`` is invalid.
    """
    out, _, _ = compute_mert_accent_with_means(
        song_audio,
        times_sec,
        radius=radius,
        hop_sec=hop_sec,
        audio_corruption=audio_corruption,
        corruption_seed=corruption_seed,
        precomputed_frame_norms=precomputed_frame_norms,
    )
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
    precomputed_post: np.ndarray | None = None,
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
        precomputed_post: Optional ``(N, D_flat)`` or ``(N - 1, D_flat)``
            float32 post-onset MERT means precomputed at matching ``radius``.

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

    n_frames = int(song_audio.shape[0])
    feat_dim = int(np.prod(song_audio.shape[1:])) if song_audio.ndim > 1 else 1
    n_gaps = n_steps - 1
    step_chunk = 128

    if precomputed_post is not None:
        post_vec = np.asarray(precomputed_post[:n_gaps], dtype=np.float32).reshape(
            n_gaps, feat_dim
        )
    else:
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
        post_vec = np.empty((n_gaps, feat_dim), dtype=np.float32)
        for start in range(0, n_gaps, step_chunk):
            end = min(n_gaps, start + step_chunk)
            post_vec[start:end] = (
                np.asarray(song_audio[post_grid[start:end]], dtype=np.float32)
                .reshape(end - start, len(post_off), feat_dim)
                .mean(axis=1)
            )

    mid_times = 0.5 * (times[:-1] + times[1:])
    mid_idx = np.clip(
        np.rint(mid_times / float(hop_sec)).astype(np.int64),
        0,
        n_frames - 1,
    )
    mid_off = np.arange(-2, 3, dtype=np.int64)
    mid_grid = np.clip(mid_idx[:, np.newaxis] + mid_off[np.newaxis, :], 0, n_frames - 1)
    mid_vec = np.empty((n_gaps, feat_dim), dtype=np.float32)
    for start in range(0, n_gaps, step_chunk):
        end = min(n_gaps, start + step_chunk)
        mid_vec[start:end] = (
            np.asarray(song_audio[mid_grid[start:end]], dtype=np.float32)
            .reshape(end - start, len(mid_off), feat_dim)
            .mean(axis=1)
        )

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


__all__ = [
    "CHROMA_CONTOUR_SIM_DIM",
    "DRUM_LOCAL_SIM_DIM",
    "FUTURE_RHYTHM_LOOKAHEAD_DIM",
    "LOCAL_AUDIO_SIM_DIM",
    "MERT_ACCENT_DIM",
    "SUSTAIN_TO_NEXT_DIM",
    "compute_chroma_contour_sim_features",
    "compute_drum_local_sim_features",
    "compute_future_rhythm_lookahead_features",
    "compute_local_audio_sim_features",
    "compute_mert_accent_features",
    "compute_mert_accent_with_means",
    "compute_post_means",
    "compute_song_frame_norms",
    "compute_sustain_to_next_features",
    "resolve_chroma_disk_cache_dir",
    "resolve_chroma_path",
    "resolve_song_chroma",
]
