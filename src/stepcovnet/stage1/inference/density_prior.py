"""Audio-conditioned song-level natural density prior for unlabeled raw audio.

Provides a single authoritative adaptation path (:func:`adapt_difficulty_pack_auto`)
called after ``adj_grid.bpm`` is known in ``predict_itgpt_pack_from_audio``:

1. **Primary (`27`-d CPU audio scaler):** Extracts tempo, RMS dynamic energy,
   acoustic onset-strength density, and frequency-band energy statistics from a
   central 30s audio excerpt (pure NumPy + SoundFile, ``~0.13 s/song``, 100%
   offline, zero external APIs) and predicts a bounded Challenge density
   multiplier in ``[0.65, 1.25]``. Fitted strictly on ID ``split == "train"``
   (``n=2,916`` unique Challenge songs across ``D-padexp``, ``AllPAD``,
   ``literature_fraxtil_orig``, and ``multigenre``; zero val/Blind OOD overlap).
   Held-out ID val (``n=148``): ``spb_MAE = 0.382`` (``r = +0.657``) vs.
   unscaled default ``0.464`` (``r = +0.422``) and ``spectral48`` prior
   ``0.443`` (``r = +0.512``).
2. **Fallback (`spectral48` prior):** Only when ``audio_path`` cannot be read
   by SoundFile (e.g. missing/unreadable/silent) and beat-synced 32-channel
   ``spectral48`` features are available, falls back cleanly to
   ``configs/generation/priors/song_density_prior.json``.
"""

from __future__ import annotations

import collections.abc
import functools
import json
import math
import os
import pathlib
from typing import Any

import numpy as np
import soundfile as sf

from stepcovnet.beat_tracking import beat_grid
from stepcovnet.stage1.inference import loaders

_REPO_ROOT = pathlib.Path(__file__).resolve().parents[4]
DEFAULT_PRIOR_PATH = (
    _REPO_ROOT / "configs" / "generation" / "priors" / "song_density_prior.json"
)
_REF_BPM = 140.0
REF_BPM = _REF_BPM
_SPECTRAL48_CHANNELS = 32
_MIN_MONOTONIC_NPS_GAP = 0.15

SAMPLE_DUR_SEC = 30.0
TARGET_SR_MAX = 24000
TARGET_SR_NOMINAL = 22050.0
N_FFT = 1024
HOP_LEN = 512
MIN_FRAMES = 8
MIN_MULTIPLIER = 0.65
MAX_MULTIPLIER = 1.25
Z_CLIP = 4.0

_EPS_PEAK = 1e-6
_EPS_NORM = 1e-12
_LOG_FLUX_SCALE = 10.0
_DB_SCALE = 20.0
_LF_MIN_HZ = 40.0
_LF_MAX_HZ = 250.0
_MID_MIN_HZ = 500.0
_MID_MAX_HZ = 4000.0
_HF_MIN_HZ = 4000.0
_HF_FLUX_MIN_HZ = 3000.0
_ONSET_PEAK_Z = 0.5
_ONSET_STRONG_Z = 1.5
_IDENTITY_MULT_TOL = 1e-4

# Standardized Ridge regression weights (alpha=50) predicting
# log(actual_challenge_spb / DEFAULT_DIFFICULTY_PACK[-1].resolve_target_density(bpm))
# over the 27 audio features extracted by extract_song_audio_features.
_SCALER_INTERCEPT = 0.05807
_FEATURE_MEAN = np.array(
    [
        0.03333, 0.29773, 0.09702, 0.42650, 0.33657, 1.45032, -11.50554,
        0.33220, 0.23259, 0.59104, 1.76770, 6.88523, 3.64160, 0.47889,
        0.28677, 0.07926, 0.17818, 0.31873, 0.68473, 0.32706, 0.24959,
        0.27302, 0.07423, 0.07496, 0.13366, 0.07130, 4.84793,
    ],
    dtype=np.float64,
)  # fmt: skip
_FEATURE_STD = np.array(
    [
        0.20775, 0.07059, 0.03445, 0.09537, 0.12440, 0.20205, 2.43199,
        0.03406, 0.08768, 0.14233, 0.30578, 1.17385, 0.78804, 0.12684,
        0.10531, 0.04350, 0.09802, 0.05075, 0.15638, 0.03706, 0.09252,
        0.05039, 0.02246, 0.03888, 0.03991, 0.02319, 0.20527,
    ],
    dtype=np.float64,
)  # fmt: skip
_SCALER_WEIGHTS = np.array(
    [
        -0.03648, 0.03599, -0.00966, -0.00521, 0.01733, -0.01081, -0.02622,
        -0.01026, 0.00036, 0.00010, -0.02142, 0.08018, 0.01031, -0.00839,
        -0.03384, 0.00828, 0.03023, 0.04913, -0.01275, -0.00650, 0.02758,
        -0.05129, 0.00125, -0.01124, 0.06796, -0.06037, 0.03434,
    ],
    dtype=np.float64,
)  # fmt: skip


def resolve_default_prior_path() -> pathlib.Path:
    """Resolve ``song_density_prior.json`` across portable, env, repo, and CWD layouts.

    Returns:
        Best existing candidate path, or :data:`DEFAULT_PRIOR_PATH` if none exist.
    """
    candidates: list[pathlib.Path] = []
    presets_env = os.environ.get("STEPCOVNET_PRESETS_DIR", "").strip()
    if presets_env:
        candidates.append(
            pathlib.Path(presets_env) / "priors" / "song_density_prior.json"
        )
    app_root_env = os.environ.get("STEPCOVNET_APP_ROOT", "").strip()
    if app_root_env:
        app_root = pathlib.Path(app_root_env)
        candidates.append(
            app_root
            / "app"
            / "configs"
            / "generation"
            / "priors"
            / "song_density_prior.json"
        )
        candidates.append(
            app_root / "configs" / "generation" / "priors" / "song_density_prior.json"
        )
    candidates.append(DEFAULT_PRIOR_PATH)
    candidates.append(
        pathlib.Path("configs") / "generation" / "priors" / "song_density_prior.json"
    )
    for cand in candidates:
        if cand.is_file():
            return cand
    return DEFAULT_PRIOR_PATH


@functools.lru_cache(maxsize=4)
def _load_song_density_prior_from_path(
    path: pathlib.Path,
) -> dict[str, Any] | None:
    """Read and parse a resolved ``song_density_prior.json`` path with LRU caching.

    Args:
        path: Resolved JSON prior file path.

    Returns:
        Parsed prior dictionary, or ``None`` if the file is missing or malformed.
    """
    if not path.is_file():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    if not isinstance(data, dict) or not isinstance(data.get("diffs"), dict):
        return None
    return data


def load_song_density_prior(
    prior_path: str | pathlib.Path | None = None,
) -> dict[str, Any] | None:
    """Load cached JSON weights for the song-level ``spectral48`` density prior.

    Resolves the default path dynamically before caching so runtime
    ``STEPCOVNET_APP_ROOT`` or ``STEPCOVNET_PRESETS_DIR`` changes never return
    a stale cached lookup.

    Args:
        prior_path: Optional override path to the JSON prior artifact.

    Returns:
        Parsed prior dictionary, or ``None`` if the file does not exist or is
        malformed.
    """
    path = (
        pathlib.Path(prior_path)
        if prior_path is not None
        else resolve_default_prior_path()
    )
    return _load_song_density_prior_from_path(path)


load_song_density_prior.cache_clear = _load_song_density_prior_from_path.cache_clear  # type: ignore[attr-defined]


def _extract_mono_features(
    mono: np.ndarray,
    sr: int,
    bpm: float | None,
    full_dur: float,
) -> np.ndarray | None:
    """Compute the 27-dim acoustic feature vector from a mono waveform excerpt."""
    if mono.size < N_FFT * 2 or sr <= 0:
        return None
    if sr > TARGET_SR_MAX:
        step = max(2, int(round(float(sr) / TARGET_SR_NOMINAL)))
        mono = mono[::step]
        sr = max(1, sr // step)
    if mono.size < N_FFT * 2:
        return None

    mono_f = np.asarray(mono, dtype=np.float32)
    if not np.all(np.isfinite(mono_f)):
        return None
    if float(np.max(np.abs(mono_f))) < _EPS_PEAK:
        return None

    n_frames = 1 + (mono_f.size - N_FFT) // HOP_LEN
    if n_frames < MIN_FRAMES:
        return None
    stride = mono_f.strides[0]
    frames = np.lib.stride_tricks.as_strided(
        mono_f,
        shape=(n_frames, N_FFT),
        strides=(HOP_LEN * stride, stride),
    )

    frame_rms = np.sqrt(np.mean(frames.astype(np.float64) ** 2, axis=1) + _EPS_NORM)
    rms_mean = float(np.mean(frame_rms))
    rms_std = float(np.std(frame_rms))
    rms_p90 = float(np.percentile(frame_rms, 90))
    rms_cv = rms_std / (rms_mean + _EPS_PEAK)
    rms_crest = rms_p90 / (rms_mean + _EPS_PEAK)
    rms_db_mean = float(np.mean(_DB_SCALE * np.log10(frame_rms + _EPS_PEAK)))

    signs = np.signbit(frames)
    frame_zcr = np.mean(signs[:, 1:] != signs[:, :-1], axis=1)
    zcr_mean = float(np.mean(frame_zcr))
    zcr_std = float(np.std(frame_zcr))

    win = np.hanning(N_FFT).astype(np.float32)
    mag = np.abs(np.fft.rfft(frames * win[None, :], axis=1)).astype(np.float64)
    power = mag * mag
    freqs = np.fft.rfftfreq(N_FFT, d=1.0 / float(sr))

    total_e = np.sum(power, axis=1) + _EPS_NORM
    lf_mask = (freqs >= _LF_MIN_HZ) & (freqs < _LF_MAX_HZ)
    mid_mask = (freqs >= _MID_MIN_HZ) & (freqs < _MID_MAX_HZ)
    hf_mask = freqs >= _HF_MIN_HZ

    lf_ratio = float(np.mean(np.sum(power[:, lf_mask], axis=1) / total_e))
    mid_ratio = float(np.mean(np.sum(power[:, mid_mask], axis=1) / total_e))
    hf_per_frame = np.sum(power[:, hf_mask], axis=1) / total_e
    hf_ratio = float(np.mean(hf_per_frame))
    hf_ratio_p90 = float(np.percentile(hf_per_frame, 90))

    nyq = max(1.0, float(sr) * 0.5)
    mag_sum = np.sum(mag, axis=1) + _EPS_NORM
    centroid = np.sum(mag * freqs[None, :], axis=1) / (mag_sum * nyq)
    spec_centroid_mean = float(np.mean(centroid))
    spec_centroid_std = float(np.std(centroid))

    log_power = np.log(power + _EPS_NORM)
    geo_mean = np.exp(np.mean(log_power, axis=1))
    arith_mean = np.mean(power, axis=1) + _EPS_NORM
    spec_flatness_mean = float(np.mean(geo_mean / arith_mean))

    log_mag = np.log1p(_LOG_FLUX_SCALE * mag)
    diff_mag = np.maximum(0.0, log_mag[1:] - log_mag[:-1])
    flux = np.mean(diff_mag, axis=1)
    flux_mean = float(np.mean(flux))
    flux_std = float(np.std(flux))
    flux_p90 = float(np.percentile(flux, 90))
    flux_ratio = flux_p90 / (flux_mean + _EPS_PEAK)

    lf_flux = (
        np.mean(diff_mag[:, lf_mask], axis=1)
        if np.any(lf_mask)
        else np.zeros(1, dtype=np.float64)
    )
    hf_flux_mask = freqs >= _HF_FLUX_MIN_HZ
    hf_flux = (
        np.mean(diff_mag[:, hf_flux_mask], axis=1)
        if np.any(hf_flux_mask)
        else np.zeros(1, dtype=np.float64)
    )
    lf_flux_mean = float(np.mean(lf_flux))
    lf_flux_p90 = float(np.percentile(lf_flux, 90))
    hf_flux_mean = float(np.mean(hf_flux))
    hf_flux_std = float(np.std(hf_flux))

    clip_dur = max(1.0, float(mono_f.size) / float(sr))
    f_med = float(np.median(flux))
    f_sd = max(_EPS_PEAK, flux_std)
    is_local_max = (flux[1:-1] > flux[:-2]) & (flux[1:-1] >= flux[2:])
    onset_peak_rate = (
        float(np.sum(is_local_max & (flux[1:-1] > (f_med + _ONSET_PEAK_Z * f_sd))))
        / clip_dur
    )
    onset_strong_rate = (
        float(np.sum(is_local_max & (flux[1:-1] > (f_med + _ONSET_STRONG_Z * f_sd))))
        / clip_dur
    )

    safe_bpm = (
        float(bpm)
        if (bpm is not None and math.isfinite(float(bpm)) and float(bpm) > 0.0)
        else REF_BPM
    )
    log_bpm = math.log(safe_bpm / REF_BPM)
    log_dur = math.log(max(1.0, float(full_dur)))

    feats = np.array(
        [
            log_bpm,
            rms_mean,
            rms_std,
            rms_p90,
            rms_cv,
            rms_crest,
            rms_db_mean,
            flux_mean,
            flux_std,
            flux_p90,
            flux_ratio,
            onset_peak_rate,
            onset_strong_rate,
            lf_ratio,
            mid_ratio,
            hf_ratio,
            hf_ratio_p90,
            lf_flux_mean,
            lf_flux_p90,
            hf_flux_mean,
            hf_flux_std,
            spec_centroid_mean,
            spec_centroid_std,
            spec_flatness_mean,
            zcr_mean,
            zcr_std,
            log_dur,
        ],
        dtype=np.float64,
    )
    if not np.all(np.isfinite(feats)):
        return None
    return feats


def extract_song_audio_features(
    audio_path: str | pathlib.Path,
    bpm: float | None = None,
) -> np.ndarray | None:
    """Extract lightweight 27-dim acoustic features from a central audio excerpt.

    Args:
        audio_path: Path to a local audio file readable by ``soundfile``.
        bpm: Optional song tempo in beats per minute (defaults to ``140.0``).

    Returns:
        1-D ``float64`` feature array of shape ``(27,)``, or ``None`` if the
        file is missing, unreadable, silent, or too short.
    """
    path = pathlib.Path(audio_path)
    if not path.is_file():
        return None
    try:
        info = sf.info(str(path))
        full_dur = float(info.duration)
        sr = int(info.samplerate)
        if full_dur <= 1.0 or sr <= 0:
            return None
        start = int(max(0.0, (full_dur - SAMPLE_DUR_SEC) * 0.5) * sr)
        frames = int(min(full_dur, SAMPLE_DUR_SEC) * sr)
        y, read_sr = sf.read(
            str(path),
            start=start,
            frames=frames,
            dtype="float32",
            always_2d=True,
        )
        mono = y.mean(axis=1)
    except (OSError, RuntimeError, ValueError, sf.SoundFileError):
        # Fallback for formats soundfile cannot decode (e.g. .m4a/.aac).
        try:
            full_mono, loaded_sr = beat_grid.load_mono_audio_cached(
                str(path), sr=int(TARGET_SR_NOMINAL)
            )
        except Exception:
            return None
        read_sr = int(loaded_sr)
        if read_sr <= 0 or full_mono.size == 0:
            return None
        full_dur = float(full_mono.size) / float(read_sr)
        if full_dur <= 1.0:
            return None
        start = int(max(0.0, (full_dur - SAMPLE_DUR_SEC) * 0.5) * read_sr)
        frames = int(min(full_dur, SAMPLE_DUR_SEC) * read_sr)
        mono = np.asarray(full_mono[start : start + frames], dtype=np.float32)
    return _extract_mono_features(mono, int(read_sr), bpm, full_dur)


def predict_density_multiplier(
    audio_path: str | pathlib.Path,
    bpm: float | None = None,
) -> float | None:
    """Predict a bounded Challenge target-density multiplier from raw audio.

    Args:
        audio_path: Path to a local audio file.
        bpm: Optional song tempo in BPM.

    Returns:
        Smooth multiplier in ``[MIN_MULTIPLIER, MAX_MULTIPLIER]``
        (``[0.65, 1.25]``), or ``None`` if ``audio_path`` cannot be scored.
    """
    feats = extract_song_audio_features(audio_path, bpm=bpm)
    if feats is None:
        return None
    z = np.clip((feats - _FEATURE_MEAN) / _FEATURE_STD, -Z_CLIP, Z_CLIP)
    log_mult = _SCALER_INTERCEPT + float(np.dot(z, _SCALER_WEIGHTS))
    return float(np.clip(math.exp(log_mult), MIN_MULTIPLIER, MAX_MULTIPLIER))


def scale_difficulty_pack_with_multiplier(
    presets: collections.abc.Sequence[loaders.DifficultyPreset],
    mult: float,
) -> tuple[loaders.DifficultyPreset, ...]:
    """Scale ``presets`` smoothly by an already-predicted ``mult``."""
    base_pack = tuple(presets)
    if not base_pack or abs(mult - 1.0) <= _IDENTITY_MULT_TOL:
        return base_pack
    return _apply_density_multiplier(base_pack, mult)


def scale_difficulty_pack(
    presets: collections.abc.Sequence[loaders.DifficultyPreset],
    audio_path: str | pathlib.Path,
    bpm: float | None = None,
) -> tuple[loaders.DifficultyPreset, ...]:
    """Scale ``presets`` smoothly by the song's predicted energy/density multiplier.

    Args:
        presets: Baseline difficulty presets (typically ``DEFAULT_DIFFICULTY_PACK``).
        audio_path: Path to the local audio file.
        bpm: Optional song tempo in BPM.

    Returns:
        Tuple of song-adapted :class:`DifficultyPreset` instances, or
        ``tuple(presets)`` unchanged if audio cannot be scored or multiplier is ``1.0``.
    """
    base_pack = tuple(presets)
    if not base_pack:
        return base_pack
    mult = predict_density_multiplier(audio_path, bpm=bpm)
    if mult is None:
        return base_pack
    return scale_difficulty_pack_with_multiplier(base_pack, mult)


def _apply_density_multiplier(
    base_pack: tuple[loaders.DifficultyPreset, ...],
    mult: float,
) -> tuple[loaders.DifficultyPreset, ...]:
    """Return a copy of ``base_pack`` scaled smoothly by positive ``mult``."""
    scaled: list[loaders.DifficultyPreset] = []
    for preset in base_pack:
        eff_max = max(float(preset.min_density), float(preset.max_density) * mult)
        eff_density = float(
            np.clip(
                float(preset.target_density) * mult,
                float(preset.min_density),
                eff_max,
            )
        )
        eff_nps = (
            float(preset.target_nps) * mult if preset.target_nps is not None else None
        )
        scaled.append(
            loaders.DifficultyPreset(
                name=preset.name,
                meter=preset.meter,
                target_density=eff_density,
                target_nps=eff_nps,
                bpm_nps_exponent=preset.bpm_nps_exponent,
                ref_bpm=preset.ref_bpm,
                min_density=preset.min_density,
                max_density=eff_max,
                allowed_slots=preset.allowed_slots,
            )
        )
    return tuple(scaled)


def extract_spectral48_summary(
    spectral48: np.ndarray,
    bpm: float,
) -> np.ndarray | None:
    """Summarize ``(n_beats, frames, 32)`` ``spectral48`` + ``bpm`` into a 97-d vector.

    Args:
        spectral48: Beat-synced 32-channel acoustic feature array.
        bpm: Song tempo in beats per minute (must be positive finite).

    Returns:
        1-D ``float64`` vector ``[mean(32), std(32), p90(32), log(bpm / 140)]``,
        or ``None`` if the input shape/values are invalid.
    """
    if not (math.isfinite(float(bpm)) and float(bpm) > 0.0):
        return None
    arr = np.asarray(spectral48, dtype=np.float32)
    if arr.ndim < 2 or arr.shape[-1] != _SPECTRAL48_CHANNELS or arr.size == 0:
        return None
    flat = arr.reshape(-1, _SPECTRAL48_CHANNELS)
    if not np.all(np.isfinite(flat)):
        return None
    mean_v = flat.mean(axis=0)
    std_v = flat.std(axis=0)
    p90_v = np.percentile(flat, 90, axis=0).astype(np.float32)
    log_bpm = np.array([math.log(max(float(bpm), 1.0) / _REF_BPM)], dtype=np.float64)
    return np.concatenate(
        [
            mean_v.astype(np.float64),
            std_v.astype(np.float64),
            p90_v.astype(np.float64),
            log_bpm,
        ]
    )


def predict_song_pack_nps(
    spectral48: np.ndarray,
    bpm: float,
    *,
    prior: dict[str, Any] | None = None,
) -> dict[str, float] | None:
    """Predict monotonic per-difficulty target NPS from ``spectral48`` and ``bpm``.

    Args:
        spectral48: Beat-synced 32-channel ``spectral48`` array.
        bpm: Song tempo in BPM.
        prior: Optional preloaded prior dictionary (defaults to
            :func:`load_song_density_prior`).

    Returns:
        Mapping from lowercase difficulty name (``beginner``..``challenge``) to
        predicted notes per second, or ``None`` if unavailable/invalid.
    """
    resolved_prior = load_song_density_prior() if prior is None else prior
    if resolved_prior is None:
        return None
    feat = extract_spectral48_summary(spectral48, bpm)
    if feat is None:
        return None
    diffs_cfg = resolved_prior.get("diffs")
    if not isinstance(diffs_cfg, dict):
        return None

    preds: dict[str, float] = {}
    prev_nps = 0.0
    for diff in ("beginner", "easy", "medium", "hard", "challenge"):
        entry = diffs_cfg.get(diff)
        if not isinstance(entry, dict):
            return None
        mu = np.asarray(entry["mean"], dtype=np.float64)
        sd = np.asarray(entry["std"], dtype=np.float64)
        w = np.asarray(entry["weights"], dtype=np.float64)
        if mu.shape != feat.shape or sd.shape != feat.shape or w.shape != feat.shape:
            return None
        safe_sd = np.where(sd < 1e-6, 1.0, sd)
        z = np.clip((feat - mu) / safe_sd, -4.0, 4.0)
        log_nps = float(entry["intercept"]) + float(np.dot(z, w))
        log_nps = float(np.clip(log_nps, math.log(0.25), math.log(9.0)))
        nps = max(prev_nps + _MIN_MONOTONIC_NPS_GAP, math.exp(log_nps))
        preds[diff] = nps
        prev_nps = nps
    return preds


def adapt_difficulty_pack(
    difficulties: collections.abc.Sequence[loaders.DifficultyPreset],
    spectral48: np.ndarray | None,
    bpm: float,
    *,
    prior: dict[str, Any] | None = None,
) -> tuple[loaders.DifficultyPreset, ...]:
    """Return a copy of ``difficulties`` adapted to the song's ``spectral48`` prior.

    Args:
        difficulties: Baseline difficulty preset sequence.
        spectral48: Beat-synced 32-channel ``spectral48`` array or ``None``.
        bpm: Song tempo in BPM.
        prior: Optional preloaded prior dictionary.

    Returns:
        Tuple of adapted :class:`DifficultyPreset` instances.
    """
    base_pack = tuple(difficulties)
    if spectral48 is None or not base_pack:
        return base_pack
    nps_map = predict_song_pack_nps(spectral48, bpm, prior=prior)
    if not nps_map:
        return base_pack

    adapted: list[loaders.DifficultyPreset] = []
    for preset in base_pack:
        key = preset.name.strip().lower()
        pred_nps = nps_map.get(key)
        if pred_nps is None or not (math.isfinite(pred_nps) and pred_nps > 0.0):
            adapted.append(preset)
            continue
        spb = float(
            np.clip(
                pred_nps * 60.0 / max(float(bpm), 1.0),
                preset.min_density,
                preset.max_density,
            )
        )
        adapted.append(
            loaders.DifficultyPreset(
                name=preset.name,
                meter=preset.meter,
                target_density=spb,
                target_nps=pred_nps,
                bpm_nps_exponent=0.0,
                ref_bpm=preset.ref_bpm,
                min_density=preset.min_density,
                max_density=preset.max_density,
                allowed_slots=preset.allowed_slots,
            )
        )
    return tuple(adapted)


def adapt_difficulty_pack_auto(
    difficulties: collections.abc.Sequence[loaders.DifficultyPreset],
    *,
    audio_path: str | pathlib.Path | None,
    spectral48: np.ndarray | None,
    bpm: float,
    prior: dict[str, Any] | None = None,
) -> tuple[loaders.DifficultyPreset, ...]:
    """Single authoritative density adaptation path using true ``bpm``.

    Uses the 27-d CPU audio scaler when ``audio_path`` is readable (better ID
    val MAE ``0.382`` vs ``0.443`` and ``r=+0.657`` vs ``+0.512``, works with
    or without ``spectral48``); falls back cleanly to the ``spectral48`` prior
    only when ``audio_path`` cannot be scored and ``spectral48`` is provided.
    """
    base_pack = tuple(difficulties)
    if not base_pack:
        return base_pack
    if audio_path is not None:
        mult = predict_density_multiplier(audio_path, bpm=bpm)
        if mult is not None:
            if abs(mult - 1.0) <= _IDENTITY_MULT_TOL:
                return base_pack
            return _apply_density_multiplier(base_pack, mult)
    if spectral48 is not None:
        return adapt_difficulty_pack(base_pack, spectral48, bpm, prior=prior)
    return base_pack


__all__ = [
    "DEFAULT_PRIOR_PATH",
    "MAX_MULTIPLIER",
    "MIN_MULTIPLIER",
    "REF_BPM",
    "SAMPLE_DUR_SEC",
    "adapt_difficulty_pack",
    "adapt_difficulty_pack_auto",
    "extract_song_audio_features",
    "extract_spectral48_summary",
    "load_song_density_prior",
    "predict_density_multiplier",
    "predict_song_pack_nps",
    "resolve_default_prior_path",
    "scale_difficulty_pack",
    "scale_difficulty_pack_with_multiplier",
]
