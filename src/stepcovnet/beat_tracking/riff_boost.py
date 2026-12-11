"""Stage-1 riff-contrast inference boosting via dual-density probability fusion."""

from __future__ import annotations

import math

import numpy as np

DEFAULT_RIFF_HIGH_DENSITY_SCALE: float = 1.65
DEFAULT_RIFF_HIGH_DENSITY_ADD: float = 0.90
DEFAULT_RIFF_HIGH_DENSITY_MAX: float = 3.20
DEFAULT_RIFF_MIN_BASE_DENSITY: float = 0.75
DEFAULT_RIFF_HIGH_PROB_FLOOR: float = 0.65
DEFAULT_RIFF_MID_BASE_FLOOR: float = 0.28
DEFAULT_RIFF_MID_HIGH_FLOOR: float = 0.50


def validate_s1_riff_boost(s1_riff_boost: float) -> float:
    """Validate Stage-1 riff-contrast boost strength.

    Args:
        s1_riff_boost: Boost strength in ``[0.0, 2.0]`` (``0.0`` disables).

    Returns:
        Validated float strength.

    Raises:
        ValueError: If ``s1_riff_boost`` is non-finite or outside ``[0.0, 2.0]``.
    """
    val = float(s1_riff_boost)
    if not math.isfinite(val) or val < 0.0 or val > 2.0:
        raise ValueError(
            f"s1_riff_boost must be finite in [0.0, 2.0], got {s1_riff_boost!r}"
        )
    return val


def resolve_riff_probe_density_and_meter(
    target_density: float,
    meter: int,
) -> tuple[float, int] | None:
    """Resolve elevated Stage-1 probe ``(target_density, meter)`` for riff contrast.

    Charts below :data:`DEFAULT_RIFF_MIN_BASE_DENSITY` (such as Beginner) return
    ``None`` so entry-level pacing stays undisturbed.

    Args:
        target_density: Base chart density in steps per beat.
        meter: Base integer chart difficulty rating.

    Returns:
        Tuple ``(high_density, high_meter)`` or ``None`` when skipped.
    """
    base_d = float(target_density)
    if not math.isfinite(base_d) or base_d < DEFAULT_RIFF_MIN_BASE_DENSITY:
        return None
    hi_d = min(
        max(
            base_d * DEFAULT_RIFF_HIGH_DENSITY_SCALE,
            base_d + DEFAULT_RIFF_HIGH_DENSITY_ADD,
        ),
        DEFAULT_RIFF_HIGH_DENSITY_MAX,
    )
    if hi_d <= base_d + 0.05:
        return None
    hi_m = min(max(int(meter), 1) + 2, 13)
    return float(hi_d), int(hi_m)


def apply_riff_boost_to_slot_probs(
    base_probs: np.ndarray,
    high_probs: np.ndarray,
    *,
    strength: float,
    high_prob_floor: float = DEFAULT_RIFF_HIGH_PROB_FLOOR,
    mid_base_floor: float = DEFAULT_RIFF_MID_BASE_FLOOR,
    mid_high_floor: float = DEFAULT_RIFF_MID_HIGH_FLOOR,
) -> np.ndarray:
    """Boost slot probabilities selectively where elevated density activates strong riffs.

    Uses a dual gate so plain verses remain un-bloated while active acoustic riffs
    and syncopated breakdowns emerge clearly:

    1. High-confidence gate: strong activation in ``high_probs`` (``>= high_prob_floor``)
       recovers dense 16th-note runs damped by low global density conditioning.
    2. Breakdown gate: borderline ``base_probs`` (``>= mid_base_floor``) reinforced by
       clear ``high_probs`` (``>= mid_high_floor``) recovers syncopated/quiet pickups.

    Args:
        base_probs: Slot probability array at base difficulty conditioning.
        high_probs: Slot probability array at elevated probe conditioning.
        strength: Non-negative boost blend strength validated by
            :func:`validate_s1_riff_boost`.
        high_prob_floor: Minimum high-density probability for direct riff activation.
        mid_base_floor: Minimum base probability for breakdown reinforcement.
        mid_high_floor: Minimum high-density probability for breakdown reinforcement.

    Returns:
        Float32 array matching ``base_probs.shape`` with fused probabilities in ``[0, 1]``.

    Raises:
        ValueError: If ``base_probs`` and ``high_probs`` shapes differ.
    """
    s = validate_s1_riff_boost(strength)
    p_base = np.asarray(base_probs, dtype=np.float32)
    p_high = np.asarray(high_probs, dtype=np.float32)
    if p_base.shape != p_high.shape:
        raise ValueError(
            f"base_probs shape {p_base.shape} != high_probs shape {p_high.shape}"
        )
    if s <= 0.0 or p_base.size == 0:
        return np.clip(p_base, 0.0, 1.0).astype(np.float32, copy=False)

    hi_gate = np.clip((p_high - float(high_prob_floor)) / 0.25, 0.0, 1.0)
    mid_gate = np.clip((p_base - float(mid_base_floor)) / 0.15, 0.0, 1.0) * np.clip(
        (p_high - float(mid_high_floor)) / 0.20, 0.0, 1.0
    )
    weight = np.clip(s * np.maximum(hi_gate, mid_gate), 0.0, 1.0)
    boosted = p_base + weight * np.maximum(p_high - p_base, 0.0)
    return np.clip(boosted, 0.0, 1.0).astype(np.float32, copy=False)


__all__ = [
    "DEFAULT_RIFF_HIGH_DENSITY_ADD",
    "DEFAULT_RIFF_HIGH_DENSITY_MAX",
    "DEFAULT_RIFF_HIGH_DENSITY_SCALE",
    "DEFAULT_RIFF_HIGH_PROB_FLOOR",
    "DEFAULT_RIFF_MID_BASE_FLOOR",
    "DEFAULT_RIFF_MID_HIGH_FLOOR",
    "DEFAULT_RIFF_MIN_BASE_DENSITY",
    "apply_riff_boost_to_slot_probs",
    "resolve_riff_probe_density_and_meter",
    "validate_s1_riff_boost",
]
