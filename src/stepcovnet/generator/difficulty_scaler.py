"""Song-adaptive Challenge target-density scaling facade.

Re-exports the single-source-of-truth 27-d CPU audio scaler implemented in
:mod:`stepcovnet.stage1.inference.density_prior` so ``stage1`` and
``generator`` share one authoritative, cycle-free density adaptation path.
"""

from __future__ import annotations

import pathlib

from stepcovnet.stage1.inference import density_prior

MAX_MULTIPLIER = density_prior.MAX_MULTIPLIER
MIN_MULTIPLIER = density_prior.MIN_MULTIPLIER
REF_BPM = density_prior.REF_BPM
SAMPLE_DUR_SEC = density_prior.SAMPLE_DUR_SEC
extract_song_audio_features = density_prior.extract_song_audio_features
scale_difficulty_pack = density_prior.scale_difficulty_pack


def predict_density_multiplier(
    audio_path: str | pathlib.Path,
    bpm: float | None = None,
) -> float:
    """Predict a bounded song-level Challenge target-density multiplier.

    Returns ``1.0`` when ``audio_path`` is missing, unreadable, or silent.
    """
    mult = density_prior.predict_density_multiplier(audio_path, bpm=bpm)
    return 1.0 if mult is None else mult


__all__ = [
    "MAX_MULTIPLIER",
    "MIN_MULTIPLIER",
    "REF_BPM",
    "SAMPLE_DUR_SEC",
    "extract_song_audio_features",
    "predict_density_multiplier",
    "scale_difficulty_pack",
]
