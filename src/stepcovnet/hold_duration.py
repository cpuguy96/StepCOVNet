"""Shared chart-style conditioning and joint hold-duration helpers for Stage 1 & 2."""

from __future__ import annotations

import math

import numpy as np
import torch
from torch.nn import functional as nn_func

from stepcovnet.selection import constants

_BASE_POWERS: tuple[int, ...] = (64, 16, 4, 1)

HOLD_DUR_EDGES_BEATS: tuple[float, ...] = (0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)
HOLD_DUR_CENTERS_BEATS: tuple[float, ...] = (
    0.5,
    1.0,
    1.5,
    2.0,
    3.0,
    4.0,
    6.0,
    8.0,
)
HOLD_DUR_NUM_BUCKETS: int = len(HOLD_DUR_EDGES_BEATS) + 1


def arrow_rows_to_codes(arrow_rows: list[str] | tuple[str, ...]) -> np.ndarray:
    """Encode 4-char StepMania note rows (treating ``4`` rolls as ``2`` holds) to ``0..255``.

    Args:
        arrow_rows: Sequence of 4-character StepMania row strings.

    Returns:
        1D ``int64`` array of quaternary arrow codes in ``0..255``.
    """
    if not arrow_rows:
        return np.zeros((0,), dtype=np.int64)
    out = np.zeros((len(arrow_rows),), dtype=np.int64)
    for idx, row in enumerate(arrow_rows):
        code = 0
        for p_idx, ch in enumerate(str(row)[: constants.N_PANELS]):
            digit = 2 if ch == "4" else (int(ch) if ch in ("0", "1", "2", "3") else 0)
            code += digit * _BASE_POWERS[p_idx]
        out[idx] = code
    return out


def encode_hold_duration_bucket(dur_beats: float) -> int:
    """Map a hold duration in beats to an integer bucket index in ``0..7``.

    Args:
        dur_beats: Positive hold duration measured in beats.

    Returns:
        Bucket index in ``[0, HOLD_DUR_NUM_BUCKETS - 1]``.
    """
    val = float(dur_beats)
    if not math.isfinite(val) or val <= 0.0:
        return 0
    for idx, edge in enumerate(HOLD_DUR_EDGES_BEATS):
        if val <= edge + 1e-6:
            return idx
    return len(HOLD_DUR_EDGES_BEATS)


def compute_hold_duration_targets_from_codes(
    arrow_codes: np.ndarray,
    beats: np.ndarray,
) -> np.ndarray:
    """Compute per-step hold-duration bucket targets ``0..7`` (``-100`` if non-hold-start).

    When a step starts multiple holds simultaneously, uses the earliest release
    duration among those panels so the duration head reflects the next release.

    Args:
        arrow_codes: 1D array of arrow codes ``(N,)``.
        beats: 1D array of monotonic beat positions ``(N,)``.

    Returns:
        ``int64`` array of shape ``(N,)`` with ``0..7`` at hold starts and
        ``-100`` elsewhere.
    """
    codes = np.asarray(arrow_codes, dtype=np.int64).reshape(-1)
    beat_arr = np.asarray(beats, dtype=np.float64).reshape(-1)
    n_steps = int(codes.shape[0])
    targets = np.full((n_steps,), -100, dtype=np.int64)
    if n_steps == 0 or beat_arr.shape[0] != n_steps:
        return targets

    digits = constants.ARROW_TO_DIGITS[codes]
    open_starts: dict[int, int] = {}
    step_durs: list[list[float]] = [[] for _ in range(n_steps)]

    for t_idx in range(n_steps):
        row = digits[t_idx]
        for panel in range(constants.N_PANELS):
            val = int(row[panel])
            if val == 3:
                st_idx = open_starts.pop(panel, None)
                if st_idx is not None:
                    dur = max(0.0, float(beat_arr[t_idx] - beat_arr[st_idx]))
                    step_durs[st_idx].append(dur)
            elif val == 2:
                open_starts[panel] = t_idx

    for t_idx, durs in enumerate(step_durs):
        if durs:
            targets[t_idx] = encode_hold_duration_bucket(min(durs))
    return targets


def compute_hold_release_log_odds(
    dur_probs: np.ndarray,
    elapsed_beats: float,
) -> float:
    """Convert predicted hold-duration distribution + elapsed beats to release log-odds.

    Uses smooth piecewise-linear interpolation across bucket upper edges so the
    release CDF increases monotonically with ``elapsed_beats``.

    Args:
        dur_probs: 1D probability distribution of shape ``(HOLD_DUR_NUM_BUCKETS,)``.
        elapsed_beats: Beats elapsed since the hold started.

    Returns:
        Log-odds ``log(P(end <= elapsed) / (1 - P(end <= elapsed)))`` clamped to
        ``[-6.0, 6.0]``.
    """
    probs = np.asarray(dur_probs, dtype=np.float64).reshape(-1)
    if probs.shape[0] != HOLD_DUR_NUM_BUCKETS:
        return 0.0
    total = float(np.sum(probs))
    if not math.isfinite(total) or total <= 0.0:
        return 0.0
    probs = np.clip(probs / total, 0.0, 1.0)

    elapsed = max(0.0, float(elapsed_beats))
    edges = (0.0,) + HOLD_DUR_EDGES_BEATS + (12.0,)
    cdf = 0.0
    for idx in range(HOLD_DUR_NUM_BUCKETS):
        lo = edges[idx]
        hi = edges[idx + 1]
        if elapsed >= hi:
            cdf += float(probs[idx])
        elif elapsed > lo:
            frac = (elapsed - lo) / max(hi - lo, 1e-6)
            cdf += float(probs[idx]) * frac
            break
        else:
            break

    p_end = min(max(cdf, 1e-3), 1.0 - 1e-3)
    return float(min(max(math.log(p_end / (1.0 - p_end)), -6.0), 6.0))


def hold_duration_ce_loss(
    logits: torch.Tensor,
    targets: torch.Tensor,
) -> torch.Tensor:
    """Compute XLA/compile-safe masked cross-entropy loss for hold duration buckets.

    Args:
        logits: Predicted bucket logits ``(..., HOLD_DUR_NUM_BUCKETS)``.
        targets: Integer bucket targets ``(...)`` with ``-100`` on ignored positions.

    Returns:
        Scalar float32 loss tensor (``0.0`` when no valid hold starts exist).
    """
    logits_f = logits.to(dtype=torch.float32).reshape(-1, HOLD_DUR_NUM_BUCKETS)
    targets_i = targets.reshape(-1).to(dtype=torch.long)
    valid = (targets_i >= 0).to(dtype=torch.float32)
    safe_targets = torch.clamp(targets_i, min=0, max=HOLD_DUR_NUM_BUCKETS - 1)
    ce = nn_func.cross_entropy(logits_f, safe_targets, reduction="none")
    denom = valid.sum().clamp(min=1.0)
    return (ce * valid).sum() / denom


__all__ = [
    "HOLD_DUR_CENTERS_BEATS",
    "HOLD_DUR_EDGES_BEATS",
    "HOLD_DUR_NUM_BUCKETS",
    "arrow_rows_to_codes",
    "compute_hold_duration_targets_from_codes",
    "compute_hold_release_log_odds",
    "encode_hold_duration_bucket",
    "hold_duration_ce_loss",
]
