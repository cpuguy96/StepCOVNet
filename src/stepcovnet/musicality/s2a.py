"""Reference-free bidirectional Stage-2A coherence & soft-F1 stats for Best-of-N."""

from __future__ import annotations

import dataclasses
import math

import numpy as np

from stepcovnet.stage2 import constants

__all__ = [
    "Stage2ACandidateStats",
    "compute_stage2a_candidate_stats",
]

_N_S2A_KINDS: int = 4
_LOGP_CLIP: tuple[float, float] = (-20.0, 0.0)
_TIMESTAMP_MATCH_TOL_SEC: float = 1e-6
_MIN_SOFT_F1_EXPECTED_MASS: float = 0.5


@dataclasses.dataclass(frozen=True)
class Stage2ACandidateStats:
    """Reference-free bidirectional Stage-2A coherence & soft-F1 stats for one candidate."""

    kind_logp: float
    kind_cal_l1: float
    hold_active_logp: float | None = None
    soft_jump_f1: float | None = None
    soft_hold_f1: float | None = None


def _clip(val: float, bounds: tuple[float, float]) -> float:
    fval = float(val)
    if not math.isfinite(fval):
        return bounds[0]
    return max(bounds[0], min(bounds[1], fval))


def _resolve_posterior_positions(
    times_sec: np.ndarray,
    post: np.ndarray,
    orig_onsets: np.ndarray | None,
) -> tuple[np.ndarray, np.ndarray] | None:
    """Jointly sort ``orig_onsets`` and ``post`` and map ``times_sec`` safely."""
    if orig_onsets is not None:
        raw_orig = np.asarray(orig_onsets, dtype=np.float64).reshape(-1)
        if raw_orig.size != post.shape[0]:
            return None
        if not bool(np.all(np.isfinite(raw_orig))):
            fin_mask = np.isfinite(raw_orig)
            raw_orig = raw_orig[fin_mask]
            post = post[fin_mask]
        if raw_orig.size > 1 and bool(np.any(np.diff(raw_orig) < 0.0)):
            order = np.argsort(raw_orig, kind="mergesort")
            orig_arr = raw_orig[order]
            post = post[order]
        else:
            orig_arr = raw_orig
        if times_sec.size == orig_arr.size and bool(
            np.all(np.abs(orig_arr - times_sec) <= _TIMESTAMP_MATCH_TOL_SEC)
        ):
            return np.arange(orig_arr.size, dtype=np.int64), post
        if orig_arr.size == 0:
            return None
        idx_hi = np.clip(np.searchsorted(orig_arr, times_sec), 0, orig_arr.size - 1)
        idx_lo = np.maximum(idx_hi - 1, 0)
        d_hi = np.abs(orig_arr[idx_hi] - times_sec)
        d_lo = np.abs(orig_arr[idx_lo] - times_sec)
        pos = np.where(d_lo < d_hi, idx_lo, idx_hi)
        best_err = np.minimum(d_lo, d_hi)
        if bool(np.any(~np.isfinite(best_err) | (best_err > _TIMESTAMP_MATCH_TOL_SEC))):
            return None
        return pos.astype(np.int64, copy=False), post
    if times_sec.size == post.shape[0]:
        return np.arange(times_sec.size, dtype=np.int64), post
    return None


def compute_stage2a_candidate_stats(
    arrow_codes: np.ndarray,
    times_sec: np.ndarray,
    *,
    orig_onsets: np.ndarray | None = None,
    stage2a_posteriors: np.ndarray | None = None,
) -> Stage2ACandidateStats | None:
    """Compute reference-free bidirectional Stage-2A likelihood, calibration, & soft-F1 stats.

    Jointly sorts ``orig_onsets`` and ``stage2a_posteriors`` when ``orig_onsets``
    is unsorted so posterior rows stay strictly aligned with note timestamps,
    and returns ``None`` if candidate timestamps do not match ``orig_onsets``.

    Args:
        arrow_codes: 1D quaternary arrow codes ``0..255`` aligned with ``times_sec``.
        times_sec: 1D sorted finite note timestamps in seconds.
        orig_onsets: Optional pre-filter onset array aligned with ``stage2a_posteriors``.
        stage2a_posteriors: Optional ``(T, 4+)`` Stage-2A posterior array
            ``[log_p_tap, log_p_jump, log_p_hs, log_p_he, (logit_hold_active)]``.

    Returns:
        :class:`Stage2ACandidateStats` or ``None`` when posteriors are absent or mismatched.
    """
    if stage2a_posteriors is None or arrow_codes.size == 0:
        return None
    post = np.asarray(stage2a_posteriors, dtype=np.float64)
    if post.ndim != 2 or post.shape[1] < _N_S2A_KINDS or post.shape[0] == 0:
        return None
    resolved = _resolve_posterior_positions(times_sec, post, orig_onsets)
    if resolved is None:
        return None
    pos, aligned_post = resolved

    raw_lp4 = aligned_post[pos, :_N_S2A_KINDS]
    logp4 = np.where(np.isfinite(raw_lp4), raw_lp4, _LOGP_CLIP[0])
    logp4 = logp4 - np.max(logp4, axis=-1, keepdims=True)
    p4 = np.exp(logp4)
    p4 = p4 / np.maximum(np.sum(p4, axis=-1, keepdims=True), 1e-12)
    clipped = np.clip(arrow_codes, 0, constants.N_ARROW_CLASSES - 1)
    kinds = constants.ARROW_TO_NOTE_KIND[clipped]
    valid = (kinds >= 0) & (kinds < _N_S2A_KINDS)
    if not bool(np.any(valid)):
        return None
    k_v = kinds[valid]
    p_v = p4[valid]
    chosen_p = np.clip(p_v[np.arange(k_v.size), k_v], 1e-9, 1.0)
    kind_lp = _clip(float(np.mean(np.log(chosen_p))), _LOGP_CLIP)
    emp = np.bincount(k_v, minlength=_N_S2A_KINDS).astype(np.float64) / float(k_v.size)
    exp = np.mean(p_v, axis=0)
    tv_l1 = max(0.0, min(1.0, 0.5 * float(np.sum(np.abs(emp - exp)))))

    # Bayes-optimal expected Jump F1 & Hold-Start F1 under bidirectional Stage-2A.
    # Gate strictly on Stage-2A expected mass (independent of candidate counts) so
    # 0-jump/0-hold charts return None for every candidate instead of rewarding noise.
    is_jump = (k_v == 1).astype(np.float64)
    p_jump = p_v[:, 1]
    exp_j = float(np.sum(p_jump))
    soft_jump_f1 = (
        max(
            0.0,
            min(
                1.0,
                float(
                    2.0 * np.sum(is_jump * p_jump) / (float(np.sum(is_jump)) + exp_j)
                ),
            ),
        )
        if exp_j >= _MIN_SOFT_F1_EXPECTED_MASS
        else None
    )
    is_hs = (k_v == 2).astype(np.float64)
    p_hs = p_v[:, 2]
    exp_h = float(np.sum(p_hs))
    soft_hold_f1 = (
        max(
            0.0,
            min(
                1.0, float(2.0 * np.sum(is_hs * p_hs) / (float(np.sum(is_hs)) + exp_h))
            ),
        )
        if exp_h >= _MIN_SOFT_F1_EXPECTED_MASS
        else None
    )

    hact_lp: float | None = None
    if aligned_post.shape[1] >= _N_S2A_KINDS + 1:
        raw_ha = aligned_post[pos, _N_S2A_KINDS]
        raw_ha = np.where(np.isfinite(raw_ha), raw_ha, 0.0)
        p_ha = 1.0 / (1.0 + np.exp(-np.clip(raw_ha, -20.0, 20.0)))
        digits = constants.ARROW_TO_DIGITS[clipped]
        holding = np.zeros((constants.N_PANELS,), dtype=np.bool_)
        active = np.zeros((clipped.size,), dtype=np.bool_)
        for t in range(clipped.size):
            row = digits[t]
            holding |= row == 2
            holding &= row != 3
            active[t] = bool(np.any(holding))
        p_match = np.where(active, p_ha, 1.0 - p_ha)
        hact_lp = _clip(float(np.mean(np.log(np.clip(p_match, 1e-9, 1.0)))), _LOGP_CLIP)
    return Stage2ACandidateStats(
        kind_logp=kind_lp,
        kind_cal_l1=tv_l1,
        hold_active_logp=hact_lp,
        soft_jump_f1=soft_jump_f1,
        soft_hold_f1=soft_hold_f1,
    )
