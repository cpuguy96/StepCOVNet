"""Stage-1 vocal-syllable inference boost using HDemucs stems48 features."""

from __future__ import annotations

import collections.abc
import math

import numpy as np

from stepcovnet.stage1.inference import loaders as onset_models

SLOTS_16TH_24TH_32ND: frozenset[int] = frozenset(
    {0, 6, 8, 12, 16, 18, 24, 30, 32, 36, 40, 42}
)
HALF_TIME_VOCAL_MAX_BPM: float = 105.0
DEFAULT_VOCAL_MIN_BASE_DENSITY: float = 0.75
_VOCAL_FLUX_CH: int = 19
_VOCAL_ATK_CH: int = 21
_VOCAL_RATIO_CH: int = 23


def validate_s1_vocal_boost(s1_vocal_boost: float) -> float:
    """Validate Stage-1 vocal-syllable boost strength in ``[0.0, 2.0]``.

    Args:
        s1_vocal_boost: Non-negative boost scale (``0.0`` disables).

    Returns:
        Validated finite float strength.

    Raises:
        ValueError: If ``s1_vocal_boost`` is non-finite or outside ``[0.0, 2.0]``.
    """
    val = float(s1_vocal_boost)
    if not math.isfinite(val) or val < 0.0 or val > 2.0:
        raise ValueError(
            f"s1_vocal_boost must be finite in [0.0, 2.0], got {s1_vocal_boost!r}"
        )
    return val


def compute_vocal_onset_scores(stems48: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Compute local-peak vocal attack scores and mix ratios from ``stems48``.

    Uses channels ``19`` (vocal sharp flux), ``21`` (vocal attack transient),
    and ``23`` (instantaneous vocal RMS share). Suppresses non-peak neighbors
    within ``±2`` slots (~1/24-beat) so sustained vowels never spam consecutive
    sub-slots.

    Args:
        stems48: Beat-aligned stems array of shape ``(n_beats, 48, 24)``.

    Returns:
        Tuple ``(peak_score, voc_ratio)`` both shaped ``(n_beats, 48)``.
    """
    arr = np.asarray(stems48, dtype=np.float32)
    if arr.ndim != 3 or arr.shape[0] == 0 or arr.shape[2] <= _VOCAL_RATIO_CH:
        empty = np.zeros(arr.shape[:2] if arr.ndim >= 2 else (0, 48), dtype=np.float32)
        return empty, empty
    n_beats, n_slots, _ = arr.shape
    voc_flux = arr[:, :, _VOCAL_FLUX_CH]
    voc_atk = arr[:, :, _VOCAL_ATK_CH]
    voc_ratio = arr[:, :, _VOCAL_RATIO_CH]

    nz_flux = voc_flux[voc_flux > 1e-4]
    if nz_flux.size == 0:
        zeros = np.zeros((n_beats, n_slots), dtype=np.float32)
        return zeros, voc_ratio
    ref_flux = max(float(np.percentile(nz_flux, 75)), 1e-3)
    nz_atk = voc_atk[voc_atk > 1e-4]
    ref_atk = max(float(np.percentile(nz_atk, 75)) if nz_atk.size > 0 else 1e-3, 1e-3)

    raw_score = (0.65 * (voc_flux / ref_flux) + 0.35 * (voc_atk / ref_atk)).reshape(-1)
    # Keep only strict/flat-left local maxima in a ±2-slot window
    n_tot = raw_score.size
    is_peak = np.ones((n_tot,), dtype=bool)
    for lag in (-2, -1):
        shifted = np.empty_like(raw_score)
        k = -lag
        shifted[:k] = -np.inf
        shifted[k:] = raw_score[:-k]
        is_peak &= raw_score > shifted
    for lag in (1, 2):
        shifted = np.empty_like(raw_score)
        shifted[:-lag] = raw_score[lag:]
        shifted[-lag:] = -np.inf
        is_peak &= raw_score >= shifted
    peak_score = np.where(is_peak, raw_score, np.float32(0.0)).reshape(n_beats, n_slots)
    return peak_score.astype(np.float32, copy=False), voc_ratio


def apply_vocal_boost_to_slot_probs(
    slot_probs: np.ndarray,
    stems48: np.ndarray | None,
    *,
    strength: float,
    target_density: float,
    bpm: float,
    allowed_slots: collections.abc.Collection[int] | None = None,
) -> tuple[np.ndarray, collections.abc.Collection[int] | None]:
    """Boost Stage-1 slot probabilities on crisp vocal syllables.

    When ``bpm < 105.0`` (half-time rap/hip-hop feel) and ``target_density >= 1.5``
    (Hard/Challenge), unlocks 32nd-note subdivisions ``{6, 18, 30, 42}`` strictly
    for sharp vocal syllable peaks while zeroing non-vocal 32nd slots so rapid
    rap cadences step cleanly without subdividing instrumental bars.

    Args:
        slot_probs: Stage-1 predicted probabilities ``(n_beats, 48)``.
        stems48: Optional ``(n_beats, 48, 24)`` stems48 feature array.
        strength: Validated boost strength in ``[0.0, 2.0]``.
        target_density: Resolved chart density in steps per beat.
        bpm: Estimated song BPM.
        allowed_slots: Base allowed 48th-beat slots for this difficulty.

    Returns:
        Tuple ``(boosted_probs, updated_allowed_slots)``.
    """
    s = validate_s1_vocal_boost(strength)
    probs = np.asarray(slot_probs, dtype=np.float32)
    if (
        s <= 0.0
        or stems48 is None
        or float(target_density) < DEFAULT_VOCAL_MIN_BASE_DENSITY
        or probs.ndim != 2
        or probs.shape[0] == 0
    ):
        return probs, allowed_slots

    n_beats = min(int(probs.shape[0]), int(stems48.shape[0]))
    peak_score, voc_ratio = compute_vocal_onset_scores(stems48[:n_beats])
    if not np.any((voc_ratio >= 0.18) & (peak_score >= 0.85)):
        return probs, allowed_slots
    out = probs.copy()
    ps = peak_score
    vr = voc_ratio
    sub = out[:n_beats]

    diff_scale = min(max((float(target_density) - 0.6) / 1.2, 0.25), 1.0)

    # 1. Reinforce standard 16th/24th/quarter slots that align with vocal syllable peaks
    std_mask = (vr >= 0.18) & (ps >= 0.85) & (sub >= 0.12)
    if np.any(std_mask):
        lift = s * diff_scale * 0.45 * np.clip((ps - 0.75) / 1.0, 0.0, 1.0)
        sub[std_mask] = np.minimum(np.float32(0.98), sub[std_mask] + lift[std_mask])

    # 2. Half-time rap flow: unlock crisp vocal peaks on 32nd slots at Hard/Challenge
    updated_allowed = allowed_slots
    if (
        float(bpm) > 0.0
        and float(bpm) < HALF_TIME_VOCAL_MAX_BPM
        and float(target_density) >= 1.5
    ):
        rap_32nd = (6, 18, 30, 42)
        base_set = (
            set(allowed_slots)
            if allowed_slots is not None
            else set(onset_models.SLOTS_16TH_24TH)
        )
        updated_allowed = frozenset(base_set | set(rap_32nd))
        sub_32_mask = np.zeros_like(std_mask)
        sub_32_mask[:, rap_32nd] = True
        rap_hit = sub_32_mask & (vr >= 0.22) & (ps >= 1.15)
        rap_clear = sub_32_mask & ~rap_hit
        out[:n_beats][rap_clear] = np.float32(0.0)
        if probs.shape[0] > n_beats:
            for s_idx in rap_32nd:
                out[n_beats:, s_idx] = np.float32(0.0)
        if np.any(rap_hit):
            rap_prob = np.minimum(
                np.float32(0.95),
                np.float32(0.50) + s * 0.25 * np.clip((ps - 1.15) / 1.0, 0.0, 1.0),
            )
            sub[rap_hit] = np.maximum(sub[rap_hit], rap_prob[rap_hit])

    return out.astype(np.float32, copy=False), updated_allowed


__all__ = [
    "DEFAULT_VOCAL_MIN_BASE_DENSITY",
    "HALF_TIME_VOCAL_MAX_BPM",
    "SLOTS_16TH_24TH_32ND",
    "apply_vocal_boost_to_slot_probs",
    "compute_vocal_onset_scores",
    "validate_s1_vocal_boost",
]
