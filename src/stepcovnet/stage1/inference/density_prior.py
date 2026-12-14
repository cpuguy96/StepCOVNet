"""Audio-conditioned song-level natural density prior for unlabeled raw audio.

Predicts per-difficulty (Beginner..Challenge) target notes-per-second directly
from the song's beat-synced 32-channel ``spectral48`` acoustic features (which
Stage-1 already extracts once per song) plus ``log(bpm / 140)``.

Fitted strictly on training charts (``D-padexp`` + ``AllPAD`` train, zero val or
Blind OOD overlap) and stored as a compact ~27 KB JSON artifact under
``configs/generation/priors/song_density_prior.json``.
"""

from __future__ import annotations

import collections.abc
import functools
import json
import math
import pathlib
from typing import Any

import numpy as np

from stepcovnet.stage1.inference import loaders

_REPO_ROOT = pathlib.Path(__file__).resolve().parents[4]
DEFAULT_PRIOR_PATH = (
    _REPO_ROOT / "configs" / "generation" / "priors" / "song_density_prior.json"
)
_REF_BPM = 140.0
_SPECTRAL48_CHANNELS = 32
_MIN_MONOTONIC_NPS_GAP = 0.15


@functools.lru_cache(maxsize=4)
def load_song_density_prior(
    prior_path: str | pathlib.Path | None = None,
) -> dict[str, Any] | None:
    """Load cached JSON weights for the song-level ``spectral48`` density prior.

    Args:
        prior_path: Optional override path to the JSON prior artifact.

    Returns:
        Parsed prior dictionary, or ``None`` if the file does not exist or is
        malformed.
    """
    path = pathlib.Path(prior_path) if prior_path is not None else DEFAULT_PRIOR_PATH
    if not path.is_file():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    if not isinstance(data, dict) or not isinstance(data.get("diffs"), dict):
        return None
    return data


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
    """Return a copy of ``difficulties`` adapted to the song's acoustic density prior.

    Falls back gracefully to ``tuple(difficulties)`` (which still uses the
    sub-linear BPM power-law in :meth:`DifficultyPreset.resolve_target_density`)
    when ``spectral48`` is absent, not 32-channel, or the prior file is missing.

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


__all__ = [
    "DEFAULT_PRIOR_PATH",
    "adapt_difficulty_pack",
    "extract_spectral48_summary",
    "load_song_density_prior",
    "predict_song_pack_nps",
]
