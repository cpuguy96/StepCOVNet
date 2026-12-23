"""Zero-training multi-bar (L4/L8/L16) phrase self-consistency slot pooling."""

from __future__ import annotations

import math

import numpy as np

DEFAULT_PHRASE_LAGS: tuple[int, ...] = (4, 8, 16)
DEFAULT_PHRASE_SIM_THRESHOLD: float = 0.85
DEFAULT_MAX_PRECOMPUTED_LAG: int = 128
PHRASE_PROB_EPS: float = 1e-6
PHRASE_NORM_EPS: float = 1e-8
PHRASE_LOGIT_CLIP: float = 20.0

__all__ = [
    "DEFAULT_MAX_PRECOMPUTED_LAG",
    "DEFAULT_PHRASE_LAGS",
    "DEFAULT_PHRASE_SIM_THRESHOLD",
    "PHRASE_LOGIT_CLIP",
    "PHRASE_NORM_EPS",
    "PHRASE_PROB_EPS",
    "apply_phrase_consistency_from_lag_sims",
    "apply_phrase_consistency_to_slot_probs",
    "precompute_beat_lag_similarities",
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


def precompute_beat_lag_similarities(
    beat_features: np.ndarray,
    *,
    max_lag: int = DEFAULT_MAX_PRECOMPUTED_LAG,
) -> tuple[np.ndarray, np.ndarray]:
    """Precompute causal beat cosine similarities for lags ``1..max_lag``.

    Args:
        beat_features: Beat-aligned audio features of shape ``(n_beats, ...)``.
        max_lag: Maximum positive beat lag to store (``>= 0``).

    Returns:
        Tuple ``(lag_sims, valid_row)`` where ``lag_sims`` has shape
        ``(n_beats, eff_max_lag)`` (float32, column ``lag - 1`` holds cosine
        similarity between beat ``t`` and beat ``t - lag``) and ``valid_row``
        is a bool mask of shape ``(n_beats,)`` indicating finite non-zero rows.
    """
    feat = np.asarray(beat_features, dtype=np.float64)
    n_beats = int(feat.shape[0]) if feat.ndim >= 1 else 0
    eff_max_lag = min(max(int(max_lag), 0), max(n_beats - 1, 0))
    if n_beats == 0:
        return np.zeros((0, 0), dtype=np.float32), np.zeros((0,), dtype=bool)
    flat = feat.reshape(n_beats, -1)
    finite_row = np.all(np.isfinite(flat), axis=1)
    safe_flat = np.where(finite_row[:, None], flat, 0.0)
    norms = np.linalg.norm(safe_flat, axis=1, keepdims=True)
    valid_row = finite_row & (norms[:, 0] > PHRASE_NORM_EPS)
    f_norm = np.zeros_like(safe_flat, dtype=np.float32)
    np.divide(safe_flat, norms, out=f_norm, where=valid_row[:, None])
    lag_sims = np.zeros((n_beats, eff_max_lag), dtype=np.float32)
    if eff_max_lag == 0:
        return lag_sims, valid_row
    # Banded BLAS SGEMM avoids 128x memory-bandwidth passes over (n_beats, D).
    block_rows = 1024
    for start in range(0, n_beats, block_rows):
        end = min(start + block_rows, n_beats)
        col_start = max(0, start - eff_max_lag)
        sim_block = f_norm[start:end] @ f_norm[col_start:end].T
        for lag in range(1, min(eff_max_lag, end - 1) + 1):
            t0 = max(start, lag)
            rows = np.arange(t0 - start, end - start)
            cols = np.arange(t0 - lag - col_start, end - lag - col_start)
            lag_sims[t0:end, lag - 1] = sim_block[rows, cols]
    return lag_sims, valid_row


def _blend_probs_from_lag_sims(
    probs: np.ndarray,
    lag_sims: np.ndarray,
    valid_row: np.ndarray,
    *,
    eff_alpha: float,
    eff_thr: float,
    lags: tuple[int, ...],
) -> np.ndarray:
    """Blend slot log-odds using precomputed causal lag similarity columns."""
    p = np.asarray(probs, dtype=np.float32)
    n_beats = int(p.shape[0])
    max_cols = int(lag_sims.shape[1]) if lag_sims.ndim == 2 else 0
    p_clip = np.clip(p.astype(np.float64), PHRASE_PROB_EPS, 1.0 - PHRASE_PROB_EPS)
    logits = np.log(p_clip / (1.0 - p_clip))
    weighted_logit = np.zeros_like(logits, dtype=np.float64)
    weight_sum = np.zeros(n_beats, dtype=np.float64)
    for raw_lag in lags:
        lag = int(raw_lag)
        if lag <= 0 or lag >= n_beats:
            continue
        if lag > max_cols:
            raise ValueError(
                f"Requested phrase lag {lag} exceeds precomputed lag_sims width {max_cols}"
            )
        sim = np.asarray(lag_sims[lag:, lag - 1], dtype=np.float64)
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


def apply_phrase_consistency_from_lag_sims(
    probs: np.ndarray,
    lag_sims: np.ndarray | None,
    valid_row: np.ndarray | None,
    *,
    alpha: float = 0.0,
    sim_threshold: float = DEFAULT_PHRASE_SIM_THRESHOLD,
    lags: tuple[int, ...] = DEFAULT_PHRASE_LAGS,
) -> np.ndarray:
    """Pool Stage-1 slot log-odds using precomputed causal lag similarities.

    Args:
        probs: Slot probability array of shape ``(n_beats, n_slots)``.
        lag_sims: Precomputed ``(n_beats, max_lag)`` similarity matrix from
            :func:`precompute_beat_lag_similarities`.
        valid_row: Boolean mask of shape ``(n_beats,)`` for valid feature rows.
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
    if eff_alpha == 0.0 or lag_sims is None or valid_row is None:
        return probs
    p = np.asarray(probs, dtype=np.float32)
    if p.ndim != 2:
        raise ValueError(f"probs must be 2D (n_beats, n_slots), got {p.shape}")
    if p.shape[0] == 0:
        return probs
    sims_arr = np.asarray(lag_sims)
    valid_arr = np.asarray(valid_row, dtype=bool).reshape(-1)
    if sims_arr.ndim != 2 or sims_arr.shape[0] != p.shape[0]:
        raise ValueError(
            f"lag_sims shape {sims_arr.shape} incompatible with probs {p.shape}"
        )
    if valid_arr.shape[0] != p.shape[0]:
        raise ValueError(
            f"valid_row length {valid_arr.shape[0]} != probs beat count {p.shape[0]}"
        )
    return _blend_probs_from_lag_sims(
        probs,
        sims_arr,
        valid_arr,
        eff_alpha=eff_alpha,
        eff_thr=eff_thr,
        lags=lags,
    )


def apply_phrase_consistency_to_slot_probs(
    probs: np.ndarray,
    beat_features: np.ndarray | None,
    *,
    alpha: float = 0.0,
    sim_threshold: float = DEFAULT_PHRASE_SIM_THRESHOLD,
    lags: tuple[int, ...] = DEFAULT_PHRASE_LAGS,
) -> np.ndarray:
    """Gently pool Stage-1 slot log-odds across acoustically repeating past bars.

    For each beat ``t`` and lag ``L`` in ``lags`` (default ``(4, 8, 16)`` beats),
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
