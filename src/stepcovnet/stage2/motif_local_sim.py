"""Klein-4-invariant local step-to-step audio similarity features for Stage-2."""

from __future__ import annotations

import os
import pathlib

import numpy as np
from scipy import signal

from stepcovnet.stage2 import constants

LOCAL_AUDIO_SIM_DIM: int = constants.LOCAL_AUDIO_SIM_DIM
DRUM_LOCAL_SIM_DIM: int = constants.DRUM_LOCAL_SIM_DIM
CHROMA_CONTOUR_SIM_DIM: int = constants.CHROMA_CONTOUR_SIM_DIM
DEFAULT_CHROMA_SR: int = 22050
DEFAULT_CHROMA_HOP_LENGTH: int = 220
_CHROMA_BINS: int = 12
_CHROMA_WIN_FRAMES: int = 3
_CHROMA_MIN_DT_SEC: float = 0.02
_CHROMA_MAX_DT_SEC: float = 2.0
_CHROMA_MONO_RUN_CAP: int = 8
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
    sim_ema[1:] = np.asarray(
        signal.lfilter(
            [_LOCAL_SIM_EMA_ALPHA],
            [1.0, -_LOCAL_SIM_EMA_DECAY],
            cos1_z[1:].astype(np.float64),
        ),
        dtype=np.float32,
    )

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
    total_slots = n_beats * n_sl
    scale_slots = float(
        slots_per_beat if (slots_per_beat is not None and slots_per_beat > 0) else n_sl
    )
    finite_b = np.where(np.isfinite(b_arr), b_arr, 0.0)
    centers = np.rint(
        np.clip(finite_b * scale_slots, 0.0, float(total_slots - 1))
    ).astype(np.int64)
    offs = np.arange(-_DRUM_POOL_PRE_SLOTS, _DRUM_POOL_POST_SLOTS + 1, dtype=np.int64)
    pool_idx = np.clip(centers[:, None] + offs[None, :], 0, total_slots - 1)
    beat_idx, slot_idx = np.divmod(pool_idx, n_sl)
    # Gather only pooled onset slots before float32 cast & finite sanitization
    # so we never copy/convert the full song's stems48_44k tensor per chart.
    sampled = np.asarray(stems48_44k[beat_idx, slot_idx][..., cols], dtype=np.float32)
    sampled = np.where(np.isfinite(sampled), sampled, 0.0)
    drum_vec = sampled.mean(axis=1)  # (N, C_drum)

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
    sim_ema[1:] = np.asarray(
        signal.lfilter(
            [_LOCAL_SIM_EMA_ALPHA],
            [1.0, -_LOCAL_SIM_EMA_DECAY],
            cos1_z[1:].astype(np.float64),
        ),
        dtype=np.float32,
    )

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


def resolve_chroma_path(audio_path: str | pathlib.Path) -> pathlib.Path | None:
    """Resolve an optional sibling ``*.chroma.npy`` sidecar for ``audio_path``."""
    ap = pathlib.Path(audio_path)
    direct = ap.with_suffix(".chroma.npy")
    if direct.is_file():
        return direct
    if ap.parent.is_dir():
        matches = sorted(ap.parent.glob("*.chroma.npy"))
        if len(matches) == 1:
            return matches[0]
    return None


def resolve_chroma_disk_cache_dir() -> pathlib.Path | None:
    """Return active ``musicality_audio`` disk cache dir or env fallback."""
    from stepcovnet.musicality import audio as musicality_audio  # noqa: PLC0415

    disk_dir = musicality_audio.get_active_musicality_audio_cache_dir()
    if disk_dir is not None:
        return disk_dir
    env_dir = os.environ.get("STEPCOVNET_MUSICALITY_AUDIO_CACHE_DIR", "").strip()
    return pathlib.Path(env_dir) if env_dir else None


def resolve_song_chroma(
    audio_path: str | pathlib.Path | None,
    *,
    chroma_sr: int = DEFAULT_CHROMA_SR,
    chroma_hop_length: int = DEFAULT_CHROMA_HOP_LENGTH,
    disallow_sibling: bool = False,
) -> tuple[np.ndarray, int, int] | None:
    """Resolve 12-bin harmonic chroma ``(chroma, sr, hop)`` shared by train and live decode.

    Checks in order:
      1. Sibling ``*.chroma.npy`` sidecar with shape ``(12, T)``.
      2. Active ``musicality_audio_cache_scope`` matching ``(sr, hop_length)``.
      3. ``musicality_audio.extract_audio_features_for_musicality`` with active
         or ``STEPCOVNET_MUSICALITY_AUDIO_CACHE_DIR`` disk cache.
    """
    if disallow_sibling or not audio_path:
        return None
    sr_i = int(chroma_sr)
    hop_i = int(chroma_hop_length)
    path_str = str(audio_path)
    sidecar = resolve_chroma_path(path_str)
    if sidecar is not None:
        try:
            arr = np.load(sidecar, allow_pickle=False)
            if arr.ndim == 2 and int(arr.shape[0]) == _CHROMA_BINS:
                return (np.asarray(arr, dtype=np.float32), sr_i, hop_i)
        except (OSError, ValueError):
            pass
    from stepcovnet.musicality import audio as musicality_audio  # noqa: PLC0415

    active_cache = musicality_audio.get_active_musicality_audio_cache()
    cache_key = (
        str(pathlib.Path(path_str).resolve()) if active_cache is not None else ""
    )
    if active_cache is not None and cache_key in active_cache:
        feats = active_cache[cache_key]
        if feats is not None and feats.sr == sr_i and feats.hop_length == hop_i:
            return (feats.chroma, int(feats.sr), int(feats.hop_length))
    disk_dir = resolve_chroma_disk_cache_dir()
    feats = musicality_audio.extract_audio_features_for_musicality(
        path_str,
        sr=sr_i,
        hop_length=hop_i,
        cache_dir=disk_dir,
    )
    if (
        active_cache is not None
        and feats is not None
        and sr_i == DEFAULT_CHROMA_SR
        and hop_i == DEFAULT_CHROMA_HOP_LENGTH
    ):
        active_cache[cache_key] = feats
    if feats is None:
        return None
    return (feats.chroma, int(feats.sr), int(feats.hop_length))


def compute_chroma_contour_sim_features(
    chroma: np.ndarray | None,
    times_sec: np.ndarray,
    *,
    sr: int = DEFAULT_CHROMA_SR,
    hop_length: int = DEFAULT_CHROMA_HOP_LENGTH,
    audio_corruption: str = constants.GROUNDING_NONE,
    corruption_seed: int = 0,
) -> np.ndarray:
    """Compute 6 Klein-4-invariant harmonic chroma & unsigned contour scalars.

    Uses strictly 12-bin harmonic chroma ``(12, T)`` and onset timestamps (ZERO
    arrow/hold labels and ZERO signed pitch-to-panel direction) so every column
    is 100% invariant under Klein-4 symmetries ``(e, H, V, HV)`` and pitch
    inversion:
      0. ``chroma_cos_prev1_z``: song-z-scored ``cos(chroma[t], chroma[t-1])``
      1. ``chroma_cos_prev1_raw``: clipped raw ``cos(chroma[t], chroma[t-1])``
      2. ``chroma_cos_prev2_z``: song-z-scored ``cos(chroma[t], chroma[t-2])``
      3. ``chroma_cos_next1_z``: song-z-scored ``cos(chroma[t], chroma[t+1])``
      4. ``abs_dp_z``: song-z-scored unsigned circular pitch-class step distance
      5. ``unsigned_contour_run_len``: ``min(mono_run, 8) / 8.0`` monotonic run
    """
    mode = str(audio_corruption).strip().lower()
    if mode not in constants.VALID_GROUNDING_MODES:
        raise ValueError(
            f"audio_corruption must be in {constants.VALID_GROUNDING_MODES}, "
            f"got {audio_corruption!r}"
        )
    times = np.asarray(times_sec, dtype=np.float64).reshape(-1)
    n_steps = int(times.shape[0])
    out = np.zeros((n_steps, CHROMA_CONTOUR_SIM_DIM), dtype=np.float32)
    if (
        n_steps <= 1
        or mode == constants.GROUNDING_ZEROS
        or chroma is None
        or chroma.ndim != 2
        or int(chroma.shape[0]) != _CHROMA_BINS
        or int(chroma.shape[1]) == 0
        or int(sr) <= 0
        or int(hop_length) <= 0
    ):
        return out

    ch_arr = np.asarray(chroma, dtype=np.float32)
    ch_arr = np.where(np.isfinite(ch_arr), ch_arr, 0.0)
    n_frames = int(ch_arr.shape[1])
    frame_norms = np.linalg.norm(ch_arr, axis=0)
    ch_u = ch_arr / np.maximum(frame_norms, _NORM_EPS)[np.newaxis, :]

    csum = np.zeros((_CHROMA_BINS, n_frames + 1), dtype=np.float64)
    np.cumsum(ch_u.astype(np.float64, copy=False), axis=1, out=csum[:, 1:])

    finite_t = np.isfinite(times)
    safe_t = np.where(finite_t, times, 0.0)
    fps = float(sr) / float(hop_length)
    f0 = np.clip(np.rint(safe_t * fps).astype(np.int64), 0, n_frames - 1)
    f1 = np.clip(f0 + _CHROMA_WIN_FRAMES, f0 + 1, n_frames)
    step_raw = (csum[:, f1] - csum[:, f0]).T / (f1 - f0).astype(np.float64)[
        :, np.newaxis
    ]
    step_raw = np.where(finite_t[:, np.newaxis], step_raw, 0.0)
    norms = np.linalg.norm(step_raw, axis=-1)
    valid_step = finite_t & (norms > _NORM_EPS)
    safe_norms = np.where(valid_step, norms, 1.0)
    unit = np.where(
        valid_step[:, np.newaxis],
        step_raw / safe_norms[:, np.newaxis],
        0.0,
    ).astype(np.float32)

    pair1_ok = valid_step[1:] & valid_step[:-1]
    cos1 = np.zeros((n_steps,), dtype=np.float32)
    cos1[1:] = np.where(
        pair1_ok,
        np.clip(np.sum(unit[1:] * unit[:-1], axis=-1), -1.0, 1.0),
        0.0,
    )
    cos1_z = np.zeros((n_steps,), dtype=np.float32)
    cos1_z[1:] = _clipped_zscore(cos1[1:])

    cos2_z = np.zeros((n_steps,), dtype=np.float32)
    if n_steps > 2:
        pair2_ok = valid_step[2:] & valid_step[:-2]
        cos2_raw = np.where(
            pair2_ok,
            np.clip(np.sum(unit[2:] * unit[:-2], axis=-1), -1.0, 1.0),
            0.0,
        )
        cos2_z[2:] = _clipped_zscore(cos2_raw)

    cos_next1_z = np.zeros((n_steps,), dtype=np.float32)
    cos_next1_z[:-1] = cos1_z[1:]

    dom_pc = np.argmax(unit, axis=-1)
    raw_diff = (dom_pc[1:] - dom_pc[:-1]) % _CHROMA_BINS
    abs_dp = np.minimum(raw_diff, _CHROMA_BINS - raw_diff).astype(np.float32)
    abs_dp = np.where(pair1_ok, abs_dp, 0.0)
    abs_dp_z = np.zeros((n_steps,), dtype=np.float32)
    abs_dp_z[1:] = _clipped_zscore(abs_dp)

    half_bins = _CHROMA_BINS // 2
    signed_dp = np.where(raw_diff > half_bins, raw_diff - _CHROMA_BINS, raw_diff)
    dt_sec = np.diff(safe_t)
    dt_ok = pair1_ok & (dt_sec > _CHROMA_MIN_DT_SEC) & (dt_sec <= _CHROMA_MAX_DT_SEC)
    cur_sign = np.where(dt_ok, np.sign(signed_dp).astype(np.int8), np.int8(0))
    n_diff = n_steps - 1
    idx = np.arange(n_diff, dtype=np.int64)
    same_as_prev = np.zeros(n_diff, dtype=bool)
    same_as_prev[1:] = (cur_sign[1:] != 0) & (cur_sign[1:] == cur_sign[:-1])
    run_start = np.maximum.accumulate(np.where(~same_as_prev, idx, 0))
    run_len = np.where(cur_sign != 0, idx - run_start + 1, 0)
    mono_run = np.zeros((n_steps,), dtype=np.float32)
    mono_run[1:] = np.minimum(run_len, _CHROMA_MONO_RUN_CAP).astype(np.float32) / float(
        _CHROMA_MONO_RUN_CAP
    )

    out[:, 0] = cos1_z
    out[:, 1] = cos1
    out[:, 2] = cos2_z
    out[:, 3] = cos_next1_z
    out[:, 4] = abs_dp_z
    out[:, 5] = mono_run

    if mode == constants.GROUNDING_SHUFFLE:
        rng = np.random.default_rng(int(corruption_seed))
        out = out[rng.permutation(n_steps)].copy()
    return out


__all__ = [
    "CHROMA_CONTOUR_SIM_DIM",
    "DEFAULT_CHROMA_HOP_LENGTH",
    "DEFAULT_CHROMA_SR",
    "DRUM_LOCAL_SIM_DIM",
    "LOCAL_AUDIO_SIM_DIM",
    "compute_chroma_contour_sim_features",
    "compute_drum_local_sim_features",
    "compute_local_audio_sim_features",
    "compute_post_means",
    "resolve_chroma_disk_cache_dir",
    "resolve_chroma_path",
    "resolve_song_chroma",
]
