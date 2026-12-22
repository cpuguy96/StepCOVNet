"""Zero-training multi-bar (L4/L8/L16) phrase self-consistency slot pooling."""

from __future__ import annotations

import math

import numpy as np

DEFAULT_PHRASE_LAGS: tuple[int, ...] = (16, 32, 64)
DEFAULT_PHRASE_SIM_THRESHOLD: float = 0.85
PHRASE_PROB_EPS: float = 1e-6
PHRASE_NORM_EPS: float = 1e-8
PHRASE_LOGIT_CLIP: float = 20.0

__all__ = [
    "DEFAULT_PHRASE_LAGS",
    "DEFAULT_PHRASE_SIM_THRESHOLD",
    "PHRASE_LOGIT_CLIP",
    "PHRASE_NORM_EPS",
    "PHRASE_PROB_EPS",
    "apply_phrase_consistency_to_slot_probs",
    "validate_s1_phrase_consistency",
]


def validate_s1_phrase_consistency(
    s1_phrase_consistency_alpha: float,
    sim_threshold: float = DEFAULT_PHRASE_SIM_THRESHOLD,
) -> tuple[float, float]:
    """Validate Stage-1 multi-bar phrase self-consistency blend and threshold.

    Args:
        s1_phrase_consistency_alpha: Log-odds blend weight in ``[0.0, 1.0]``
            (``0.0`` disables and guarantees strict bit-for-bit parity).
        sim_threshold: Minimum beat-feature cosine similarity in ``[0.0, 1.0]``
            required to pool a past repeated-phrase beat.

    Returns:
        Tuple ``(alpha, sim_threshold)`` as floats.

    Raises:
        ValueError: If either value is non-finite or outside ``[0.0, 1.0]``.
    """
    alpha = float(s1_phrase_consistency_alpha)
    if not math.isfinite(alpha) or alpha < 0.0 or alpha > 1.0:
        raise ValueError(
            "s1_phrase_consistency_alpha must be finite in [0.0, 1.0], "
            f"got {s1_phrase_consistency_alpha!r}"
        )
    thr = float(sim_threshold)
    if not math.isfinite(thr) or thr < 0.0 or thr > 1.0:
        raise ValueError(
            "s1_phrase_consistency_sim_threshold must be finite in [0.0, 1.0], "
            f"got {sim_threshold!r}"
        )
    return alpha, thr


def apply_phrase_consistency_to_slot_probs(
    probs: np.ndarray,
    beat_features: np.ndarray | None,
    *,
    alpha: float = 0.0,
    sim_threshold: float = DEFAULT_PHRASE_SIM_THRESHOLD,
    lags: tuple[int, ...] = DEFAULT_PHRASE_LAGS,
) -> np.ndarray:
    """Gently pool Stage-1 slot log-odds across acoustically repeating past bars.

    For each beat ``t`` and lag ``L`` in ``lags`` (default ``(16, 32, 64)`` beats),
    computes cosine similarity between ``beat_features[t]`` and
    ``beat_features[t - L]``. Whenever ``sim >= sim_threshold``, pools
    ``(1 - alpha) * logit(t) + alpha * sum_w(logit(t - L))``.

    Args:
        probs: Slot probability array of shape ``(n_beats, n_slots)``.
        beat_features: Beat-aligned audio features of shape ``(n_beats, ...)``.
            Trailing dimensions are flattened so sub-beat alignment is preserved.
        alpha: Blend weight in ``[0.0, 1.0]`` (``0.0`` returns ``probs`` unchanged).
        sim_threshold: Cosine similarity gate in ``[0.0, 1.0]``.
        lags: Positive beat lags representing repeating bar/phrase periods.

    Returns:
        ``probs`` unchanged when disabled or unmatched; otherwise float32 array
        with pooled probabilities in ``(0, 1)``.

    Raises:
        ValueError: If parameters are out of bounds or beat lengths differ.
    """
    eff_alpha, eff_thr = validate_s1_phrase_consistency(alpha, sim_threshold)
    if eff_alpha == 0.0 or beat_features is None:
        return probs
    p = np.asarray(probs, dtype=np.float32)
    feat = np.asarray(beat_features, dtype=np.float64)
    if p.ndim != 2:
        raise ValueError(f"probs must be 2D (n_beats, n_slots), got {p.shape}")
    if p.shape[0] == 0:
        return probs
    if feat.shape[0] != p.shape[0]:
        raise ValueError(
            f"beat_features beat count {feat.shape[0]} != probs beat count {p.shape[0]}"
        )
    n_beats = int(p.shape[0])
    flat = feat.reshape(n_beats, -1)
    finite_row = np.all(np.isfinite(flat), axis=1)
    safe_flat = np.where(finite_row[:, None], flat, 0.0)
    norms = np.linalg.norm(safe_flat, axis=1, keepdims=True)
    valid_row = finite_row & (norms[:, 0] > PHRASE_NORM_EPS)
    f_norm = np.zeros_like(safe_flat, dtype=np.float64)
    np.divide(safe_flat, norms, out=f_norm, where=valid_row[:, None])

    p_clip = np.clip(p.astype(np.float64), PHRASE_PROB_EPS, 1.0 - PHRASE_PROB_EPS)
    logits = np.log(p_clip / (1.0 - p_clip))
    weighted_logit = np.zeros_like(logits, dtype=np.float64)
    weight_sum = np.zeros(n_beats, dtype=np.float64)
    for raw_lag in lags:
        lag = int(raw_lag)
        if lag <= 0 or lag >= n_beats:
            continue
        sim = np.sum(f_norm[lag:] * f_norm[:-lag], axis=1)
        match = valid_row[lag:] & valid_row[:-lag] & (sim >= eff_thr)
        w = np.where(match, sim, 0.0)
        weighted_logit[lag:] += np.where(
            match[:, None], sim[:, None] * logits[:-lag], 0.0
        )
        weight_sum[lag:] += w

    has_match = weight_sum > 0.0
    if not bool(np.any(has_match)):
        return probs
    ref_logit = weighted_logit[has_match] / weight_sum[has_match, None]
    blended = (1.0 - eff_alpha) * logits[has_match] + eff_alpha * ref_logit
    out = p.copy()
    out[has_match] = (
        1.0 / (1.0 + np.exp(-np.clip(blended, -PHRASE_LOGIT_CLIP, PHRASE_LOGIT_CLIP)))
    ).astype(np.float32)
    return out
