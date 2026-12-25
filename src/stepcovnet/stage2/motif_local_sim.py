"""Klein-4-invariant local step-to-step audio similarity features for Stage-2."""

from __future__ import annotations

import numpy as np

from stepcovnet.stage2 import constants

LOCAL_AUDIO_SIM_DIM: int = constants.LOCAL_AUDIO_SIM_DIM
DRUM_LOCAL_SIM_DIM: int = constants.DRUM_LOCAL_SIM_DIM
_DRUM_FULLBAND_COLS: tuple[int, ...] = (
    0,
    1,
    2,
    3,
    4,
    5,
    24,
    25,
    26,
    27,
    28,
    29,
    30,
    31,
    32,
    33,
    34,
    35,
)
_DRUM_BASE_COLS: tuple[int, ...] = (0, 1, 2, 3, 4, 5)
_DRUM_POOL_PRE_SLOTS: int = 2
_DRUM_POOL_POST_SLOTS: int = 3
_ZSCORE_CLIP: float = 4.0
_ZSCORE_EPS: float = 1e-6
_NORM_EPS: float = 1e-6
_LOCAL_SIM_EMA_DECAY: float = 0.6
_LOCAL_SIM_EMA_ALPHA: float = 0.4


def _clipped_zscore(values: np.ndarray) -> np.ndarray:
    """Song-normalize a non-empty 1D feature vector into clipped ``[-4, 4]`` float32.

    Intentionally keeps raw z-score units in ``[-4, 4]`` (unlike
    ``motif_audio._clipped_zscore``, which rescales to ``[-1, 1]``) so EMA and
    consecutive-step deltas match trained local-similarity checkpoints.
    """
    arr = np.asarray(values, dtype=np.float32)
    mean = float(np.mean(arr))
    std = float(np.std(arr))
    if std < _ZSCORE_EPS:
        return np.zeros_like(arr, dtype=np.float32)
    return np.clip((arr - mean) / std, -_ZSCORE_CLIP, _ZSCORE_CLIP).astype(np.float32)


def compute_post_means(
    song_audio: np.ndarray,
    times_sec: np.ndarray,
    *,
    radius: int = constants.DDCL_AUDIO_RADIUS,
    hop_sec: float = constants.MEL_HOP_SEC,
) -> np.ndarray:
    """Compute edge-clamped ``(N, D_flat)`` float32 post-onset audio means."""
    times = np.asarray(times_sec, dtype=np.float64).reshape(-1)
    n_steps = int(times.shape[0])
    n_frames = int(song_audio.shape[0])
    feat_dim = int(np.prod(song_audio.shape[1:])) if song_audio.ndim > 1 else 1
    if n_steps == 0 or n_frames == 0:
        return np.zeros((n_steps, feat_dim), dtype=np.float32)
    center_idx = np.clip(
        np.rint(times / float(hop_sec)).astype(np.int64),
        0,
        n_frames - 1,
    )
    r = max(1, int(radius))
    post_off = np.arange(0, r + 1, dtype=np.int64)
    post_grid = np.clip(
        center_idx[:, np.newaxis] + post_off[np.newaxis, :], 0, n_frames - 1
    )
    post_vec = np.empty((n_steps, feat_dim), dtype=np.float32)
    step_chunk = 128
    for start in range(0, n_steps, step_chunk):
        end = min(n_steps, start + step_chunk)
        post_vec[start:end] = (
            np.asarray(song_audio[post_grid[start:end]], dtype=np.float32)
            .reshape(end - start, len(post_off), feat_dim)
            .mean(axis=1)
        )
    return post_vec


def compute_local_audio_sim_features(
    song_audio: np.ndarray | None,
    times_sec: np.ndarray,
    *,
    radius: int = constants.DDCL_AUDIO_RADIUS,
    hop_sec: float = constants.MEL_HOP_SEC,
    audio_corruption: str = constants.GROUNDING_NONE,
    corruption_seed: int = 0,
    precomputed_post: np.ndarray | None = None,
) -> np.ndarray:
    """Compute 6 Klein-4-invariant local step-to-step audio coherence scalars.

    Uses strictly audio embeddings and onset timestamps (ZERO future arrow/hold
    labels) to expose consecutive-step pitch/timbre repetition vs melodic sweep:
      0. ``cos_prev1_z``: song-z-scored ``cos(post[t], post[t-1])``
      1. ``cos_prev1_raw``: clipped raw ``cos(post[t], post[t-1])`` in ``[-1, 1]``
      2. ``cos_prev2_z``: song-z-scored ``cos(post[t], post[t-2])`` (A-B-A cue)
      3. ``cos_next1_z``: song-z-scored ``cos(post[t], post[t+1])`` (lookahead)
      4. ``l2_step_change_z``: song-z-scored normalized ``||post[t] - post[t-1]||``
      5. ``local_sim_ema``: continuous EMA ``s[t] = 0.6 * s[t-1] + 0.4 * cos_prev1_z[t]``

    Args:
        song_audio: 100 Hz audio feature array ``(F, D)`` or ``(F, L, D)``, or ``None``.
        times_sec: Sorted step timestamps in seconds, shape ``(N,)``.
        radius: Frame radius for post-onset audio windows.
        hop_sec: Frame hop in seconds (default ``0.01`` = 100 Hz).
        audio_corruption: ``"none"``, ``"shuffle"``, or ``"zeros"``.
        corruption_seed: Deterministic RNG seed when ``audio_corruption="shuffle"``.
        precomputed_post: Optional ``(N, D_flat)`` float32 post-onset means
            reused from :func:`compute_mert_accent_with_means`.

    Returns:
        Float32 array of shape ``(N, constants.LOCAL_AUDIO_SIM_DIM)``.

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
    out = np.zeros((n_steps, LOCAL_AUDIO_SIM_DIM), dtype=np.float32)
    if (
        n_steps <= 1
        or mode == constants.GROUNDING_ZEROS
        or (
            precomputed_post is None
            and (song_audio is None or song_audio.shape[0] == 0)
        )
    ):
        return out

    if precomputed_post is not None:
        post_vec = np.asarray(precomputed_post[:n_steps], dtype=np.float32).reshape(
            n_steps, -1
        )
    else:
        assert song_audio is not None
        post_vec = compute_post_means(song_audio, times, radius=radius, hop_sec=hop_sec)

    norms = np.maximum(np.linalg.norm(post_vec, axis=-1), _NORM_EPS)
    unit = post_vec / norms[:, np.newaxis]

    cos1 = np.zeros((n_steps,), dtype=np.float32)
    cos1[1:] = np.clip(np.sum(unit[1:] * unit[:-1], axis=-1), -1.0, 1.0)
    cos1_z = np.zeros((n_steps,), dtype=np.float32)
    cos1_z[1:] = _clipped_zscore(cos1[1:])

    cos2_z = np.zeros((n_steps,), dtype=np.float32)
    if n_steps > 2:
        cos2_raw = np.clip(np.sum(unit[2:] * unit[:-2], axis=-1), -1.0, 1.0)
        cos2_z[2:] = _clipped_zscore(cos2_raw)

    cos_next1_z = np.zeros((n_steps,), dtype=np.float32)
    cos_next1_z[:-1] = cos1_z[1:]

    l2_diff = np.linalg.norm(post_vec[1:] - post_vec[:-1], axis=-1) / np.maximum(
        norms[1:] + norms[:-1], _NORM_EPS
    )
    l2_z = np.zeros((n_steps,), dtype=np.float32)
    l2_z[1:] = _clipped_zscore(l2_diff)

    sim_ema = np.zeros((n_steps,), dtype=np.float32)
    ema_val = 0.0
    for i in range(1, n_steps):
        ema_val = _LOCAL_SIM_EMA_DECAY * ema_val + _LOCAL_SIM_EMA_ALPHA * float(
            cos1_z[i]
        )
        sim_ema[i] = ema_val

    out[:, 0] = cos1_z
    out[:, 1] = cos1
    out[:, 2] = cos2_z
    out[:, 3] = cos_next1_z
    out[:, 4] = l2_z
    out[:, 5] = sim_ema

    if mode == constants.GROUNDING_SHUFFLE:
        rng = np.random.default_rng(int(corruption_seed))
        out = out[rng.permutation(n_steps)].copy()
    return out


def compute_drum_local_sim_features(
    stems48_44k: np.ndarray | None,
    beats: np.ndarray,
    *,
    slots_per_beat: int | None = None,
    audio_corruption: str = constants.GROUNDING_NONE,
    corruption_seed: int = 0,
) -> np.ndarray:
    """Compute 6 Klein-4-invariant vocal-free drum-stem local similarity scalars.

    Uses isolated HDemucs drum + kick/snare/hi-hat subband channels from
    beat-synced ``(n_beats, 48, 36)`` ``stems48_44k`` (or ``(n_beats, 48, 24)``
    ``stems48``) and onset beat positions (ZERO future arrow/hold labels):
      0. ``drum_cos_prev1_z``: song-z-scored ``cos(drum[t], drum[t-1])``
      1. ``drum_cos_prev1_raw``: clipped raw ``cos(drum[t], drum[t-1])`` in ``[-1, 1]``
      2. ``drum_cos_prev2_z``: song-z-scored ``cos(drum[t], drum[t-2])``
      3. ``drum_cos_next1_z``: song-z-scored ``cos(drum[t], drum[t+1])``
      4. ``drum_energy_z``: song-z-scored drum-subband onset energy ``||drum[t]||``
      5. ``drum_sim_ema``: continuous EMA ``s[t] = 0.6 * s[t-1] + 0.4 * drum_cos_prev1_z[t]``
    """
    mode = str(audio_corruption).strip().lower()
    if mode not in constants.VALID_GROUNDING_MODES:
        raise ValueError(
            f"audio_corruption must be in {constants.VALID_GROUNDING_MODES}, "
            f"got {audio_corruption!r}"
        )
    b_arr = np.asarray(beats, dtype=np.float64).reshape(-1)
    n_steps = int(b_arr.shape[0])
    out = np.zeros((n_steps, DRUM_LOCAL_SIM_DIM), dtype=np.float32)
    if (
        n_steps <= 1
        or mode == constants.GROUNDING_ZEROS
        or stems48_44k is None
        or stems48_44k.ndim != 3
        or stems48_44k.shape[0] == 0
        or stems48_44k.shape[1] == 0
        or stems48_44k.shape[2] < len(_DRUM_BASE_COLS)
    ):
        return out

    n_beats, n_sl, n_ch = (
        int(stems48_44k.shape[0]),
        int(stems48_44k.shape[1]),
        int(stems48_44k.shape[2]),
    )
    cols = _DRUM_FULLBAND_COLS if n_ch >= 36 else _DRUM_BASE_COLS
    drum_flat = np.asarray(stems48_44k[:, :, cols], dtype=np.float32).reshape(
        n_beats * n_sl, len(cols)
    )
    drum_flat = np.where(np.isfinite(drum_flat), drum_flat, 0.0)
    total_slots = int(drum_flat.shape[0])
    scale_slots = float(
        slots_per_beat if (slots_per_beat is not None and slots_per_beat > 0) else n_sl
    )
    finite_b = np.where(np.isfinite(b_arr), b_arr, 0.0)
    centers = np.rint(
        np.clip(finite_b * scale_slots, 0.0, float(total_slots - 1))
    ).astype(np.int64)
    offs = np.arange(-_DRUM_POOL_PRE_SLOTS, _DRUM_POOL_POST_SLOTS + 1, dtype=np.int64)
    pool_idx = np.clip(centers[:, None] + offs[None, :], 0, total_slots - 1)
    drum_vec = drum_flat[pool_idx].mean(axis=1)  # (N, C_drum)

    norms = np.linalg.norm(drum_vec, axis=-1)
    safe_norms = np.maximum(norms, _NORM_EPS)
    unit = drum_vec / safe_norms[:, np.newaxis]

    cos1 = np.zeros((n_steps,), dtype=np.float32)
    cos1[1:] = np.clip(np.sum(unit[1:] * unit[:-1], axis=-1), -1.0, 1.0)
    cos1_z = np.zeros((n_steps,), dtype=np.float32)
    cos1_z[1:] = _clipped_zscore(cos1[1:])

    cos2_z = np.zeros((n_steps,), dtype=np.float32)
    if n_steps > 2:
        cos2_raw = np.clip(np.sum(unit[2:] * unit[:-2], axis=-1), -1.0, 1.0)
        cos2_z[2:] = _clipped_zscore(cos2_raw)

    cos_next1_z = np.zeros((n_steps,), dtype=np.float32)
    cos_next1_z[:-1] = cos1_z[1:]

    energy_z = _clipped_zscore(norms)

    sim_ema = np.zeros((n_steps,), dtype=np.float32)
    ema_val = 0.0
    for i in range(1, n_steps):
        ema_val = _LOCAL_SIM_EMA_DECAY * ema_val + _LOCAL_SIM_EMA_ALPHA * float(
            cos1_z[i]
        )
        sim_ema[i] = ema_val

    out[:, 0] = cos1_z
    out[:, 1] = cos1
    out[:, 2] = cos2_z
    out[:, 3] = cos_next1_z
    out[:, 4] = energy_z
    out[:, 5] = sim_ema

    if mode == constants.GROUNDING_SHUFFLE:
        rng = np.random.default_rng(int(corruption_seed))
        out = out[rng.permutation(n_steps)].copy()
    return out


__all__ = [
    "DRUM_LOCAL_SIM_DIM",
    "LOCAL_AUDIO_SIM_DIM",
    "compute_drum_local_sim_features",
    "compute_local_audio_sim_features",
    "compute_post_means",
]
