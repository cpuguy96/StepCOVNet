"""Stage-1 hold/slot priors, jump-guard calibration, and step scoring/finalization."""

from __future__ import annotations

import contextlib
import contextvars
import math
from collections.abc import Iterator
from typing import Any

import numpy as np

from stepcovnet.stage2 import constants, hold_state, kind_planner, playability
from stepcovnet.stage2.evaluation.sampling import (
    cycle_guard,
    decode,
    drum_repeat_guard,
    fast_transitions,
    fourgram_guard,
    guards,
    trill_guard,
)

__all__ = [
    "DEFAULT_S1_HOLD_END_ALPHA",
    "DEFAULT_S1_HOLD_END_CENTER",
    "DEFAULT_S1_HOLD_PRIOR_ALPHA",
    "DEFAULT_S1_HOLD_PRIOR_BY_DIFFICULTY",
    "DEFAULT_S1_HOLD_PRIOR_CENTER",
    "DEFAULT_S1_HOLD_PRIOR_JUMP_GUARD",
    "DEFAULT_S1_JUMP_PRIOR_ALPHA",
    "DEFAULT_S1_JUMP_PRIOR_CENTER",
    "DEFAULT_S1_SLOT_PROB_GATE_WIDTH",
    "DEFAULT_S2A_JUMP_LOGODDS_BETA",
    "DEFAULT_S2A_LOGODDS_BETA",
    "DEFAULT_S2A_LOGODDS_CLAMP",
    "DEFAULT_S2A_POOL_MODE",
    "DEFAULT_S2A_POOL_WEIGHT",
    "VALID_MBR_MODES",
    "VALID_S1_HOLD_PRIOR_JUMP_GUARDS",
    "VALID_S2A_POOL_MODES",
    "apply_s1_hold_prior_with_jump_guard",
    "apply_s1_jump_prior",
    "apply_s2a_kind_marginal_pool",
    "apply_s2a_logodds_kind_deltas",
    "calibrate_s1_hold_start_probs",
    "compute_s1_hold_end_bias",
    "compute_s1_hold_prior_bias",
    "compute_s1_jump_prior_delta",
    "compute_s1_slot_confidence_gate",
    "compute_s2a_jump_logodds_delta",
    "compute_s2a_logodds_kind_deltas",
    "finalize_step_choice",
    "get_active_s2a_jump_logodds_beta",
    "resolve_s1_hold_prior_params",
    "s2a_jump_logodds_scope",
    "score_step_logits",
    "two_foot_jump_mask",
    "validate_hold_lookahead_options",
    "validate_s1_hold_end_params",
    "validate_s1_hold_prior_jump_guard",
    "validate_s1_jump_prior_params",
    "validate_s2a_jump_logodds_beta",
    "validate_s2a_logodds_beta",
    "validate_s2a_pool_mode",
    "validate_s2a_pool_weight",
]


DEFAULT_S1_HOLD_PRIOR_ALPHA: float = 1.0
DEFAULT_S1_HOLD_PRIOR_CENTER: float = 0.25
DEFAULT_S1_HOLD_END_ALPHA: float = 0.0
DEFAULT_S1_HOLD_END_CENTER: float = 0.68
DEFAULT_S1_JUMP_PRIOR_ALPHA: float = 0.0
DEFAULT_S1_JUMP_PRIOR_CENTER: float = 0.25
DEFAULT_S1_HOLD_PRIOR_JUMP_GUARD: str = "none"
VALID_S1_HOLD_PRIOR_JUMP_GUARDS: tuple[str, ...] = (
    "none",
    "scale_non_jump",
    "gate_jump",
    "preserve_jump_odds",
)
DEFAULT_S1_SLOT_PROB_GATE_WIDTH: float = 0.15
DEFAULT_S2A_LOGODDS_BETA: float = 0.0
DEFAULT_S2A_JUMP_LOGODDS_BETA: float = 0.0
DEFAULT_S2A_LOGODDS_CLAMP: float = 4.0
DEFAULT_S2A_POOL_WEIGHT: float = 0.0
DEFAULT_S2A_POOL_MODE: str = "geo"
VALID_S2A_POOL_MODES: tuple[str, ...] = ("geo", "linear")
_POOL_PROB_EPS: float = 1e-12
_S2A_JUMP_KIND_IDX: int = 1

_ACTIVE_S2A_JUMP_LOGODDS_BETA: contextvars.ContextVar[float] = contextvars.ContextVar(
    "_ACTIVE_S2A_JUMP_LOGODDS_BETA", default=DEFAULT_S2A_JUMP_LOGODDS_BETA
)

_ACTIVE_NOTE_KIND_IDX: np.ndarray = np.flatnonzero(
    constants.ARROW_TO_NOTE_KIND < kind_planner.N_ACTIVE_NOTE_KINDS
)
_ACTIVE_NOTE_KIND_IDS: np.ndarray = constants.ARROW_TO_NOTE_KIND[_ACTIVE_NOTE_KIND_IDX]
_LOG_TRAIN_KIND_PRIOR_BY_DIFF: dict[str, np.ndarray] = {
    diff: np.log(np.asarray(vals, dtype=np.float64)).astype(np.float32)
    for diff, vals in kind_planner.STAGE2A_TRAIN_KIND_PRIOR_BY_DIFF.items()
}


def validate_s1_hold_prior_jump_guard(jump_guard: str) -> str:
    """Validate Stage-1 hold-prior jump-guard mode.

    Args:
        jump_guard: Jump-protection mode for positive Stage-1 hold prior.

    Returns:
        Normalized jump-guard mode string.

    Raises:
        ValueError: If ``jump_guard`` is not in ``VALID_S1_HOLD_PRIOR_JUMP_GUARDS``.
    """
    norm = str(jump_guard).strip().lower()
    if norm not in VALID_S1_HOLD_PRIOR_JUMP_GUARDS:
        raise ValueError(
            "s1_hold_prior_jump_guard must be one of "
            f"{VALID_S1_HOLD_PRIOR_JUMP_GUARDS}, got {jump_guard!r}"
        )
    return norm


DEFAULT_S1_HOLD_PRIOR_BY_DIFFICULTY: dict[str, tuple[float, float]] = {
    "beginner": (0.0, 0.25),
    "easy": (1.0, 0.12),
    "medium": (1.0, 0.18),
    "hard": (1.0, 0.25),
    "challenge": (1.0, 0.25),
}


def resolve_s1_hold_prior_params(
    difficulty: str,
    *,
    alpha: float = DEFAULT_S1_HOLD_PRIOR_ALPHA,
    center: float = DEFAULT_S1_HOLD_PRIOR_CENTER,
    per_difficulty: bool = False,
) -> tuple[float, float]:
    """Resolve effective ``(alpha, center)`` for Stage-1 hold-start prior."""
    alpha_f = float(alpha)
    center_f = float(center)
    if not per_difficulty or alpha_f == 0.0:
        return alpha_f, center_f
    key = str(difficulty).strip().lower()
    spec = DEFAULT_S1_HOLD_PRIOR_BY_DIFFICULTY.get(key)
    if spec is None:
        return alpha_f, center_f
    diff_alpha, diff_center = spec
    scale = alpha_f / DEFAULT_S1_HOLD_PRIOR_ALPHA
    return float(diff_alpha * scale), float(diff_center)


def compute_s1_slot_confidence_gate(
    slot_prob: float,
    *,
    slot_gate: float = 0.0,
    slot_gate_width: float = DEFAULT_S1_SLOT_PROB_GATE_WIDTH,
) -> float:
    """Return smooth confidence gate in ``[0, 1]`` from Stage-1 ``slot_prob``.

    Returns ``1.0`` when ``slot_gate <= 0.0`` or inputs are non-finite.
    """
    gate_f = float(slot_gate)
    if not math.isfinite(gate_f) or gate_f <= 0.0:
        return 1.0
    p_f = float(slot_prob)
    if not math.isfinite(p_f):
        return 1.0
    width_f = float(slot_gate_width)
    if not math.isfinite(width_f) or width_f <= 1e-6:
        return 1.0 if p_f >= gate_f else 0.0
    lo = gate_f - width_f
    return float(min(max((p_f - lo) / width_f, 0.0), 1.0))


def calibrate_s1_hold_start_probs(
    s1_hold_probs: np.ndarray | None,
    s1_slot_probs: np.ndarray | None,
    *,
    slot_gate: float = 0.0,
    slot_gate_width: float = DEFAULT_S1_SLOT_PROB_GATE_WIDTH,
) -> np.ndarray | None:
    """Gate Stage-1 ``hold_start`` probabilities using Stage-1 ``slot_prob`` confidence."""
    if s1_hold_probs is None or s1_slot_probs is None:
        return s1_hold_probs
    gate_f = float(slot_gate)
    if not math.isfinite(gate_f) or gate_f <= 0.0:
        return s1_hold_probs
    hp = np.asarray(s1_hold_probs, dtype=np.float32).reshape(-1)
    sp = np.asarray(s1_slot_probs, dtype=np.float32).reshape(-1)
    if hp.shape[0] != sp.shape[0]:
        raise ValueError(
            f"s1_slot_probs length ({sp.shape[0]}) must match s1_hold_probs ({hp.shape[0]})"
        )
    if hp.size == 0:
        return hp.copy()
    width_f = float(slot_gate_width)
    sp_clean = np.where(np.isfinite(sp), np.clip(sp, 0.0, 1.0), 1.0)
    if not math.isfinite(width_f) or width_f <= 1e-6:
        gates = np.where(sp_clean >= gate_f, 1.0, 0.0).astype(np.float32)
    else:
        gates = np.clip((sp_clean - (gate_f - width_f)) / width_f, 0.0, 1.0).astype(
            np.float32
        )
    hp_clean = np.where(np.isfinite(hp), np.clip(hp, 0.0, 1.0), 0.0).astype(np.float32)
    return (hp_clean * gates).astype(np.float32)


def compute_s1_hold_prior_bias(
    s1_hold_probs: np.ndarray | None,
    t_idx: int,
    *,
    alpha: float = DEFAULT_S1_HOLD_PRIOR_ALPHA,
    center: float = DEFAULT_S1_HOLD_PRIOR_CENTER,
    s1_slot_probs: np.ndarray | None = None,
    slot_gate: float = 0.0,
    slot_gate_width: float = DEFAULT_S1_SLOT_PROB_GATE_WIDTH,
) -> float:
    """Compute additive Stage-2 hold-start logit prior from Stage-1 ``hold_event`` prob.

    Args:
        s1_hold_probs: Optional 1D array of per-step Stage-1 hold-start
            probabilities aligned with the decoded onset sequence.
        t_idx: Current step index.
        alpha: Scaling weight multiplying ``(clip(p, 0, 1) * gate - center)``.
        center: Centering probability threshold above which hold starts are boosted.
        s1_slot_probs: Optional 1D array of per-step Stage-1 slot probabilities.
        slot_gate: Confidence floor below which ``s1_hold_probs`` is attenuated
            (``<= 0.0`` disables slot-probability gating).
        slot_gate_width: Linear transition width below ``slot_gate``.

    Returns:
        Scalar logit bias to add to ``hold_start_bias``, or ``0.0`` when inactive.
    """
    alpha_f = float(alpha)
    if (
        s1_hold_probs is None
        or alpha_f == 0.0
        or t_idx < 0
        or t_idx >= int(s1_hold_probs.shape[0])
    ):
        return 0.0
    p = float(s1_hold_probs[t_idx])
    if not math.isfinite(p):
        return 0.0
    p_eff = min(max(p, 0.0), 1.0)
    if (
        s1_slot_probs is not None
        and float(slot_gate) > 0.0
        and 0 <= t_idx < int(s1_slot_probs.shape[0])
    ):
        p_eff *= compute_s1_slot_confidence_gate(
            float(s1_slot_probs[t_idx]),
            slot_gate=slot_gate,
            slot_gate_width=slot_gate_width,
        )
    return alpha_f * (p_eff - float(center))


def validate_s1_hold_end_params(alpha: float, center: float) -> tuple[float, float]:
    """Validate Stage-1 ``hold_end`` prior scaling ``alpha`` and ``center``."""
    alpha_f = float(alpha)
    if not math.isfinite(alpha_f) or alpha_f < 0.0:
        raise ValueError(f"s1_hold_end_alpha must be finite and >= 0.0, got {alpha!r}")
    center_f = float(center)
    if not math.isfinite(center_f) or not (0.0 <= center_f <= 1.0):
        raise ValueError(
            f"s1_hold_end_center must be finite and in [0.0, 1.0], got {center!r}"
        )
    return alpha_f, center_f


def compute_s1_hold_end_bias(
    s1_hold_end_probs: np.ndarray | None,
    t_idx: int,
    *,
    holding: np.ndarray | None,
    alpha: float = DEFAULT_S1_HOLD_END_ALPHA,
    center: float = DEFAULT_S1_HOLD_END_CENTER,
    s1_slot_probs: np.ndarray | None = None,
    slot_gate: float = 0.0,
    slot_gate_width: float = DEFAULT_S1_SLOT_PROB_GATE_WIDTH,
) -> float:
    """Compute active-hold-gated Stage-2 ``hold_end`` logit bias from Stage-1 probs.

    Returns ``0.0`` when ``alpha == 0.0``, ``s1_hold_end_probs`` is ``None`` or
    out of bounds, or no panel is currently held (``not np.any(holding > 0)``).
    """
    alpha_f = float(alpha)
    if (
        s1_hold_end_probs is None
        or not math.isfinite(alpha_f)
        or alpha_f == 0.0
        or holding is None
        or not bool(np.any(np.asarray(holding) > 0.0))
        or t_idx < 0
        or t_idx >= int(s1_hold_end_probs.shape[0])
    ):
        return 0.0
    p = float(s1_hold_end_probs[t_idx])
    if not math.isfinite(p):
        return 0.0
    delta = min(max(p, 0.0), 1.0) - float(center)
    if (
        s1_slot_probs is not None
        and float(slot_gate) > 0.0
        and 0 <= t_idx < int(s1_slot_probs.shape[0])
    ):
        delta *= compute_s1_slot_confidence_gate(
            float(s1_slot_probs[t_idx]),
            slot_gate=slot_gate,
            slot_gate_width=slot_gate_width,
        )
    return alpha_f * delta


def apply_s1_hold_prior_with_jump_guard(
    logits: np.ndarray,
    delta: float,
    *,
    jump_guard: str = DEFAULT_S1_HOLD_PRIOR_JUMP_GUARD,
    valid_mask: np.ndarray | None = None,
) -> np.ndarray:
    """Apply Stage-1 hold-start prior ``delta`` with optional jump protection.

    Args:
        logits: 1D array of pre-prior Stage-2 class logits of shape ``(256,)``.
        delta: Signed Stage-1 hold-start prior logit bias.
        jump_guard: Jump-protection mode (``"none"``, ``"scale_non_jump"``,
            ``"gate_jump"``, or ``"preserve_jump_odds"``).
        valid_mask: Optional boolean legality mask restricting the pre-prior
            softmax probability calculation.

    Returns:
        Logit array with the guarded Stage-1 hold prior applied.
    """
    guard = validate_s1_hold_prior_jump_guard(jump_guard)
    delta_f = float(delta)
    if delta_f == 0.0 or not math.isfinite(delta_f):
        return logits
    if guard == "none" or delta_f < 0.0:
        out = logits.copy()
        out[constants.IS_HOLD_START_CLASS] += delta_f
        return out
    probs = guards._compute_raw_probs(logits, valid_mask=valid_mask)
    if probs is None:
        return logits
    if guard == "scale_non_jump":
        p_jump = float(probs[constants.IS_JUMP_CLASS].sum())
        eff_delta = delta_f * min(max(1.0 - p_jump, 0.0), 1.0)
        if eff_delta == 0.0:
            return logits
        out = logits.copy()
        out[constants.IS_HOLD_START_CLASS] += eff_delta
        return out
    if guard == "gate_jump":
        p_jump = float(probs[constants.IS_JUMP_CLASS].sum())
        p_hold_start = float(probs[constants.IS_HOLD_START_CLASS].sum())
        if p_jump > p_hold_start:
            return logits
        out = logits.copy()
        out[constants.IS_HOLD_START_CLASS] += delta_f
        return out
    p_non_jump = float(probs[~constants.IS_JUMP_CLASS].sum())
    p_hold = float(probs[guards._NON_JUMP_HOLD_START_CLASS].sum())
    if p_hold <= 0.0 or p_non_jump <= 0.0:
        return logits
    frac = min(max(p_hold / p_non_jump, 0.0), 1.0)
    jump_shift = (
        delta_f + math.log(frac)
        if delta_f > 500.0
        else math.log1p(math.expm1(delta_f) * frac)
    )
    out = logits.copy()
    out[guards._NON_JUMP_HOLD_START_CLASS] += delta_f
    if jump_shift != 0.0:
        out[constants.IS_JUMP_CLASS] += jump_shift
    return out


def validate_s1_jump_prior_params(alpha: float, center: float) -> tuple[float, float]:
    """Validate Stage-1 ``jump_event`` prior scaling ``alpha`` and ``center``."""
    alpha_f = float(alpha)
    if not math.isfinite(alpha_f) or alpha_f < 0.0:
        raise ValueError(
            f"s1_jump_prior_alpha must be finite and >= 0.0, got {alpha!r}"
        )
    center_f = float(center)
    if not math.isfinite(center_f) or not (0.0 <= center_f <= 1.0):
        raise ValueError(
            f"s1_jump_prior_center must be finite and in [0.0, 1.0], got {center!r}"
        )
    return alpha_f, center_f


def compute_s1_jump_prior_delta(
    s1_jump_probs: np.ndarray | None,
    t_idx: int,
    *,
    alpha: float = 0.0,
    center: float = 0.5,
) -> float:
    """Compute signed Stage-2 jump logit bias from Stage-1 jump_head probs."""
    a = float(alpha)
    if s1_jump_probs is None or not math.isfinite(a) or a == 0.0:
        return 0.0
    if t_idx < 0 or t_idx >= int(s1_jump_probs.shape[0]):
        return 0.0
    p = float(s1_jump_probs[t_idx])
    return a * (min(max(p, 0.0), 1.0) - float(center)) if math.isfinite(p) else 0.0


def _build_two_foot_jump_mask_lut() -> np.ndarray:
    """Precompute ``(16, 256)`` mask of 2-foot jump actions (never 3/4-panel hands)."""
    digits = constants.ARROW_TO_DIGITS
    pressed = (digits == 1) | (digits == 2)
    released = digits == 3
    lut = np.zeros((16, constants.N_ARROW_CLASSES), dtype=bool)
    for bits in range(16):
        held = np.array(
            [((bits >> c) & 1) != 0 for c in range(constants.N_PANELS)], dtype=bool
        )
        still_held = held[None, :] & (~released)
        total_active = np.sum(still_held | pressed, axis=-1)
        lut[bits] = constants.IS_JUMP_CLASS & (total_active <= 2)
    lut.setflags(write=False)
    return lut


_TWO_FOOT_JUMP_MASK_LUT: np.ndarray = _build_two_foot_jump_mask_lut()


def two_foot_jump_mask(hold_bits: int) -> np.ndarray:
    """Return read-only ``(256,)`` mask of jump classes with <= 2 active panels."""
    bits = int(hold_bits)
    if not (0 <= bits < 16):
        raise ValueError(f"hold_bits must be in [0, 15], got {hold_bits!r}")
    return _TWO_FOOT_JUMP_MASK_LUT[bits]


def _holding_to_bits(holding: np.ndarray) -> int:
    arr = np.asarray(holding, dtype=np.float32).reshape(-1)
    bits = 0
    for c in range(min(constants.N_PANELS, int(arr.shape[0]))):
        if float(arr[c]) > 0.5:
            bits |= 1 << c
    return bits


def apply_s1_jump_prior(
    logits: np.ndarray,
    delta: float,
    *,
    jump_mask: np.ndarray | None = None,
) -> np.ndarray:
    """Apply signed Stage-1/Stage-2A jump logit bias to eligible jump classes."""
    d = float(delta)
    if d == 0.0 or not math.isfinite(d):
        return logits
    out = logits.copy()
    out[constants.IS_JUMP_CLASS if jump_mask is None else jump_mask] += d
    return out


def validate_s2a_logodds_beta(beta: float) -> float:
    """Validate Stage-2A prior-normalized log-odds fusion weight ``beta >= 0``."""
    beta_f = float(beta)
    if not math.isfinite(beta_f) or beta_f < 0.0:
        raise ValueError(f"s2a_logodds_beta must be finite and >= 0.0, got {beta!r}")
    return beta_f


def validate_s2a_jump_logodds_beta(beta: float) -> float:
    """Validate Stage-2A jump-only positive log-odds fusion weight ``beta >= 0``."""
    if isinstance(beta, (bool, np.bool_)):
        raise ValueError(
            f"s2a_jump_logodds_beta must be finite and >= 0.0, got {beta!r}"
        )
    beta_f = float(beta)
    if not math.isfinite(beta_f) or beta_f < 0.0:
        raise ValueError(
            f"s2a_jump_logodds_beta must be finite and >= 0.0, got {beta!r}"
        )
    return beta_f


def get_active_s2a_jump_logodds_beta() -> float:
    """Return active Stage-2A jump-only positive log-odds weight in this context."""
    return _ACTIVE_S2A_JUMP_LOGODDS_BETA.get()


@contextlib.contextmanager
def s2a_jump_logodds_scope(
    beta: float = DEFAULT_S2A_JUMP_LOGODDS_BETA,
) -> Iterator[float]:
    """Bind Stage-2A jump-only positive log-odds fusion weight within a ``with`` block."""
    val = validate_s2a_jump_logodds_beta(beta)
    token = _ACTIVE_S2A_JUMP_LOGODDS_BETA.set(val)
    try:
        yield val
    finally:
        _ACTIVE_S2A_JUMP_LOGODDS_BETA.reset(token)


def compute_s2a_jump_logodds_delta(
    stage2a_posteriors: np.ndarray | None,
    t_idx: int,
    *,
    beta: float = DEFAULT_S2A_JUMP_LOGODDS_BETA,
    clamp: float = DEFAULT_S2A_LOGODDS_CLAMP,
    difficulty: str | None = None,
) -> float:
    """Compute positive-only jump log-odds shift ``beta * max(0, log p_s2a(jump) - log pi_jump)``.

    Boosts jump classes only when Stage-2A exceeds the difficulty jump prior,
    leaving taps, hold-starts, and hold-ends untouched (zero hold inflation).
    """
    beta_f = float(beta)
    if (
        stage2a_posteriors is None
        or not math.isfinite(beta_f)
        or beta_f <= 0.0
        or t_idx < 0
        or t_idx >= int(stage2a_posteriors.shape[0])
        or int(stage2a_posteriors.shape[1]) <= _S2A_JUMP_KIND_IDX
    ):
        return 0.0
    lp_jump = float(stage2a_posteriors[t_idx, _S2A_JUMP_KIND_IDX])
    if not math.isfinite(lp_jump):
        return 0.0
    log_pi = (
        _LOG_TRAIN_KIND_PRIOR_BY_DIFF.get(
            str(difficulty).strip().lower(),
            kind_planner.STAGE2A_LOG_TRAIN_KIND_PRIOR,
        )
        if difficulty is not None
        else kind_planner.STAGE2A_LOG_TRAIN_KIND_PRIOR
    )
    llr = lp_jump - float(log_pi[_S2A_JUMP_KIND_IDX])
    if llr <= 0.0:
        return 0.0
    clamp_f = float(clamp)
    if math.isfinite(clamp_f) and clamp_f > 0.0:
        llr = min(llr, clamp_f)
    return float(beta_f * llr)


def compute_s2a_logodds_kind_deltas(
    stage2a_posteriors: np.ndarray | None,
    t_idx: int,
    *,
    beta: float = DEFAULT_S2A_LOGODDS_BETA,
    clamp: float = DEFAULT_S2A_LOGODDS_CLAMP,
    difficulty: str | None = None,
    per_diff_prior: bool = False,
) -> np.ndarray | None:
    """Compute prior-normalized log-odds shifts ``beta * (log p_s2a - log pi_train)``.

    Args:
        stage2a_posteriors: Optional ``(N, 5)`` array whose first 4 columns are
            ``log_p_kind = log_softmax(kind_logits)`` for ``[tap, jump, hs, he]``.
        t_idx: Current step index.
        beta: Non-negative Product-of-Experts fusion weight (``0.0`` disables).
        clamp: Symmetric bound on ``log p_s2a - log pi_train`` before scaling.
        difficulty: Optional difficulty name when ``per_diff_prior=True``.
        per_diff_prior: Use difficulty-conditioned training prior instead of global.

    Returns:
        Float32 array of shape ``(4,)`` or ``None`` when inactive.
    """
    beta_f = float(beta)
    if (
        stage2a_posteriors is None
        or not math.isfinite(beta_f)
        or beta_f <= 0.0
        or t_idx < 0
        or t_idx >= int(stage2a_posteriors.shape[0])
    ):
        return None
    row = np.asarray(
        stage2a_posteriors[t_idx, : kind_planner.N_ACTIVE_NOTE_KINDS],
        dtype=np.float64,
    )
    if not bool(np.all(np.isfinite(row))):
        return None
    if per_diff_prior and difficulty is not None:
        log_pi = _LOG_TRAIN_KIND_PRIOR_BY_DIFF.get(
            str(difficulty).strip().lower(),
            kind_planner.STAGE2A_LOG_TRAIN_KIND_PRIOR,
        ).astype(np.float64)
    else:
        log_pi = kind_planner.STAGE2A_LOG_TRAIN_KIND_PRIOR.astype(np.float64)
    llr = row - log_pi
    clamp_f = float(clamp)
    if math.isfinite(clamp_f) and clamp_f > 0.0:
        llr = np.clip(llr, -clamp_f, clamp_f)
    return (beta_f * llr).astype(np.float32)


def apply_s2a_logodds_kind_deltas(
    logits: np.ndarray,
    kind_deltas: np.ndarray | None,
) -> np.ndarray:
    """Add 4-way active note-kind log-odds deltas across all 256 arrow classes."""
    if kind_deltas is None:
        return logits
    d = np.asarray(kind_deltas, dtype=np.float32).reshape(-1)
    if d.shape[0] != kind_planner.N_ACTIVE_NOTE_KINDS or not bool(
        np.all(np.isfinite(d))
    ):
        return logits
    if not bool(np.any(d != 0.0)):
        return logits
    out = logits.copy()
    out[_ACTIVE_NOTE_KIND_IDX] += d[_ACTIVE_NOTE_KIND_IDS]
    return out


def validate_s2a_pool_weight(weight: float) -> float:
    """Validate Stage-2A kind-marginal pooling weight ``weight in [0, 1]``."""
    w = float(weight)
    if not math.isfinite(w) or not (0.0 <= w <= 1.0):
        raise ValueError(
            f"s2a_kind_pool_weight must be finite and in [0.0, 1.0], got {weight!r}"
        )
    return w


def validate_s2a_pool_mode(pool_mode: str) -> str:
    """Validate Stage-2A kind-marginal pooling mode (``"geo"`` or ``"linear"``)."""
    norm = str(pool_mode).strip().lower()
    if norm not in VALID_S2A_POOL_MODES:
        raise ValueError(
            f"s2a_kind_pool_mode must be one of {VALID_S2A_POOL_MODES}, got {pool_mode!r}"
        )
    return norm


def apply_s2a_kind_marginal_pool(
    logits: np.ndarray,
    stage2a_posteriors: np.ndarray | None,
    t_idx: int,
    *,
    weight: float = DEFAULT_S2A_POOL_WEIGHT,
    pool_mode: str = DEFAULT_S2A_POOL_MODE,
    valid_mask: np.ndarray | None = None,
    clamp: float = DEFAULT_S2A_LOGODDS_CLAMP,
) -> np.ndarray:
    """Pool Stage-2 and Stage-2A active note-kind marginals.

    Under ``pool_mode="geo"`` (default), computes log-linear pooling
    ``Delta_k = weight * (log p_s2a(k) - log p_s2(k))`` yielding
    ``p_fused(k) proportional to p_s2(k)**(1-w) * p_s2a(k)**w``.

    Under ``pool_mode="linear"``, computes the exact probability mixture
    ``p_fused(k) = (1 - w) * p_s2(k) + w * p_s2a(k)`` over legal active note
    kinds (avoiding AM-GM shrinkage of minority jump/hold-start classes) and
    applies the exact per-kind log-ratio shift ``log(p_fused(k) / p_s2(k))`` to
    preserve Stage-2's within-kind arrow-panel distribution.

    Args:
        logits: 1D Stage-2 class logits of shape ``(256,)``.
        stage2a_posteriors: Optional ``(N, 5)`` Stage-2A posteriors whose first
            4 columns hold ``log_p_kind``.
        t_idx: Current step index.
        weight: Convex pooling weight in ``[0.0, 1.0]`` (``0.0`` disables).
        pool_mode: Pooling rule (``"geo"`` or ``"linear"``).
        valid_mask: Optional boolean legality mask over the 256 arrow classes.
        clamp: Symmetric bound on per-kind logit shift before scaling.

    Returns:
        Logit array with calibrated kind-marginal pooling applied.
    """
    mode = validate_s2a_pool_mode(pool_mode)
    w = validate_s2a_pool_weight(weight)
    if (
        stage2a_posteriors is None
        or w <= 0.0
        or t_idx < 0
        or t_idx >= int(stage2a_posteriors.shape[0])
    ):
        return logits
    n_active = kind_planner.N_ACTIVE_NOTE_KINDS
    lp_s2a = np.asarray(stage2a_posteriors[t_idx, :n_active], dtype=np.float64)
    if not bool(np.all(np.isfinite(lp_s2a))):
        return logits
    probs = guards._compute_raw_probs(logits, valid_mask=valid_mask)
    if probs is None:
        return logits
    p_s2_k = decode.NOTE_KIND_MASK_MAT[:n_active] @ probs
    active_mask = p_s2_k > _POOL_PROB_EPS
    if int(np.count_nonzero(active_mask)) < 2:
        return logits
    p_s2_sum = float(np.sum(p_s2_k[active_mask]))
    p_s2_act = np.maximum(p_s2_k[active_mask] / p_s2_sum, _POOL_PROB_EPS)
    lp_s2a_act = lp_s2a[active_mask]
    m_s2a = float(np.max(lp_s2a_act))
    exp_s2a = np.exp(lp_s2a_act - m_s2a)
    s2a_sum = max(float(np.sum(exp_s2a)), _POOL_PROB_EPS)
    clamp_f = float(clamp)
    deltas = np.zeros((n_active,), dtype=np.float32)
    if mode == "linear":
        p_s2_act = p_s2_act / float(np.sum(p_s2_act))
        p_s2a_act = exp_s2a / s2a_sum
        p_fused = (1.0 - w) * p_s2_act + w * p_s2a_act
        p_fused = p_fused / max(float(np.sum(p_fused)), _POOL_PROB_EPS)
        diff = np.log(np.maximum(p_fused, _POOL_PROB_EPS)) - np.log(
            np.maximum(p_s2_act, _POOL_PROB_EPS)
        )
        if math.isfinite(clamp_f) and clamp_f > 0.0:
            diff = np.clip(diff, -clamp_f, clamp_f)
        deltas[active_mask] = diff.astype(np.float32)
    else:
        lp_s2_act = np.log(p_s2_act)
        lse_s2a = m_s2a + math.log(s2a_sum)
        lp_s2a_norm = lp_s2a_act - lse_s2a
        diff = lp_s2a_norm - lp_s2_act
        if math.isfinite(clamp_f) and clamp_f > 0.0:
            diff = np.clip(diff, -clamp_f, clamp_f)
        deltas[active_mask] = (w * diff).astype(np.float32)
    return apply_s2a_logodds_kind_deltas(logits, deltas)


VALID_MBR_MODES: tuple[str, ...] = ("mbr", "map")


def validate_hold_lookahead_options(
    hold_lookahead: int,
    mbr_beam: int,
    *,
    hold_lookahead_margin: float = 0.0,
    mbr_mode: str = "mbr",
) -> tuple[int, int, float, str]:
    """Validate constrained hold-state lookahead and MBR decoding parameters.

    Args:
        hold_lookahead: Lookahead horizon ``H >= 0`` (``0`` disables lookahead).
        mbr_beam: Candidate beam width ``K >= 1`` (``<= 1`` disables branching).
        hold_lookahead_margin: Finite non-negative log-probability gap gate
            above which lookahead is skipped (``0.0`` triggers on all steps
            with hold-state divergence in top-``K``).
        mbr_mode: Trajectory aggregation rule (``"mbr"`` or ``"map"``).

    Returns:
        Validated ``(horizon, beam_width, margin, mbr_mode)`` tuple.

    Raises:
        ValueError: If any parameter is out of bounds or non-finite.
    """
    if isinstance(hold_lookahead, bool) or int(hold_lookahead) < 0:
        raise ValueError(
            f"hold_lookahead must be an integer >= 0, got {hold_lookahead!r}"
        )
    if isinstance(mbr_beam, bool) or int(mbr_beam) < 1:
        raise ValueError(f"mbr_beam must be an integer >= 1, got {mbr_beam!r}")
    margin_f = float(hold_lookahead_margin)
    if not math.isfinite(margin_f) or margin_f < 0.0:
        raise ValueError(
            f"hold_lookahead_margin must be finite and >= 0.0, got {hold_lookahead_margin!r}"
        )
    mode_s = str(mbr_mode).strip().lower()
    if mode_s not in VALID_MBR_MODES:
        raise ValueError(f"mbr_mode must be one of {VALID_MBR_MODES}, got {mbr_mode!r}")
    return int(hold_lookahead), int(mbr_beam), margin_f, mode_s


def score_step_logits(
    raw_logits: np.ndarray,
    *,
    generated: list[int],
    holding: np.ndarray,
    is_last_step: bool,
    hold_start_bias: float,
    enforce_validity: bool,
    repetition_penalty_base: float,
    beats: np.ndarray | None = None,
    t_idx: int = 0,
    hold_chain_penalty: float = guards.DEFAULT_HOLD_CHAIN_PENALTY,
    foot_state: hold_state.FootStanceState | None = None,
    times_sec: np.ndarray | None = None,
    crossover_penalty: float = 0.0,
    doublestep_penalty: float = 0.0,
    extreme_twist_penalty: float = 0.0,
    facing_state: guards.TorsoFacingState | playability.BioMechState | None = None,
    precomputed_legal_mask: np.ndarray | None = None,
    precomputed_crossed_mask: np.ndarray | None = None,
    streak_penalty: float = guards.DEFAULT_STREAK_PENALTY,
    s1_slot_prob: float | None = None,
    s1_slot_gate: float = 0.0,
    s1_slot_gate_width: float = DEFAULT_S1_SLOT_PROB_GATE_WIDTH,
    s1_slot_penalty: float = 0.0,
    s1_hold_prior_bias: float = 0.0,
    s1_hold_prior_jump_guard: str = DEFAULT_S1_HOLD_PRIOR_JUMP_GUARD,
    s1_hold_end_bias: float = 0.0,
    s1_jump_prior_bias: float = 0.0,
    s2a_logodds_kind_deltas: np.ndarray | None = None,
    s2a_posteriors: np.ndarray | None = None,
    s2a_kind_pool_weight: float = DEFAULT_S2A_POOL_WEIGHT,
    s2a_kind_pool_mode: str = DEFAULT_S2A_POOL_MODE,
    s2a_jump_logodds_beta: float | None = None,
    hold_dur_release_bias: np.ndarray | None = None,
    motif_chart: Any = None,
) -> np.ndarray:
    """Apply repetition, hold, playability penalties, and validity mask to step logits."""
    guard = validate_s1_hold_prior_jump_guard(s1_hold_prior_jump_guard)
    hold_bits = _holding_to_bits(holding)
    dr_cfg = drum_repeat_guard.get_active_drum_repeat_guard()
    drum_rep_active = hold_bits == 0 and drum_repeat_guard.is_drum_repeat_step(
        motif_chart, t_idx, dr_cfg
    )
    exempt_rep_code: int | None = None
    last_single_panel = -1
    if drum_rep_active and generated:
        last_c = int(generated[-1])
        if 0 <= last_c < constants.N_ARROW_CLASSES:
            last_single_panel = int(guards._SINGLE_STEP_PANEL[last_c])
            if last_single_panel >= 0:
                exempt_rep_code = last_c
    logits_v = decode.apply_itgpt_repetition_penalty(
        raw_logits,
        generated,
        base=repetition_penalty_base,
        exempt_code=exempt_rep_code,
    )
    legal_mask: np.ndarray | None = (
        (
            precomputed_legal_mask
            if precomputed_legal_mask is not None
            else hold_state.valid_action_mask(holding, is_last_step=is_last_step)
        )
        if (enforce_validity or float(crossover_penalty) < 0.0)
        else None
    )
    if motif_chart is not None and getattr(motif_chart, "motif_prior_alpha", 0.0) > 0.0:
        from stepcovnet.stage2.evaluation import motif_prior  # noqa: PLC0415

        if logits_v is raw_logits:
            logits_v = logits_v.copy()
        motif_prior.apply_motif_prior_row_inplace(
            logits_v,
            t_idx=t_idx,
            generated=generated,
            legal_mask=legal_mask if enforce_validity else None,
            chart=motif_chart,
        )
    if guard == "none":
        total_hold_bias = float(hold_start_bias) + float(s1_hold_prior_bias)
        if total_hold_bias != 0.0:
            logits_v = logits_v.copy()
            logits_v[constants.IS_HOLD_START_CLASS] += total_hold_bias
    else:
        if hold_start_bias != 0.0:
            logits_v = logits_v.copy()
            logits_v[constants.IS_HOLD_START_CLASS] += float(hold_start_bias)
        if float(s1_hold_prior_bias) != 0.0:
            logits_v = apply_s1_hold_prior_with_jump_guard(
                logits_v,
                float(s1_hold_prior_bias),
                jump_guard=guard,
                valid_mask=legal_mask if enforce_validity else None,
            )
    he_bias = float(s1_hold_end_bias)
    if (
        he_bias != 0.0
        and math.isfinite(he_bias)
        and bool(np.any(np.asarray(holding) > 0.0))
    ):
        he_mask = (
            legal_mask
            if legal_mask is not None
            else (
                precomputed_legal_mask
                if precomputed_legal_mask is not None
                else hold_state.valid_action_mask(holding, is_last_step=is_last_step)
            )
        )
        if bool(np.any(he_mask[constants.IS_HOLD_END_CLASS])):
            logits_v = logits_v.copy()
            logits_v[constants.IS_HOLD_END_CLASS] += he_bias
    jb = float(s1_jump_prior_bias)
    if jb != 0.0 and math.isfinite(jb):
        logits_v = apply_s1_jump_prior(logits_v, jb)
    if s2a_logodds_kind_deltas is not None:
        logits_v = apply_s2a_logodds_kind_deltas(logits_v, s2a_logodds_kind_deltas)
    eff_s2a_jmp_beta = (
        get_active_s2a_jump_logodds_beta()
        if s2a_jump_logodds_beta is None
        else validate_s2a_jump_logodds_beta(s2a_jump_logodds_beta)
    )
    if eff_s2a_jmp_beta > 0.0 and s2a_posteriors is not None:
        jmp_delta = compute_s2a_jump_logodds_delta(
            s2a_posteriors,
            t_idx,
            beta=eff_s2a_jmp_beta,
            difficulty=getattr(motif_chart, "difficulty", None),
        )
        if jmp_delta > 0.0:
            logits_v = apply_s1_jump_prior(
                logits_v, jmp_delta, jump_mask=two_foot_jump_mask(hold_bits)
            )
    if s2a_posteriors is not None and float(s2a_kind_pool_weight) > 0.0:
        logits_v = apply_s2a_kind_marginal_pool(
            logits_v,
            s2a_posteriors,
            t_idx,
            weight=s2a_kind_pool_weight,
            pool_mode=s2a_kind_pool_mode,
            valid_mask=legal_mask if enforce_validity else None,
        )
    if hold_dur_release_bias is not None and bool(np.any(np.asarray(holding) > 0.5)):
        hd_arr = np.asarray(hold_dur_release_bias, dtype=np.float32).reshape(-1)
        if hd_arr.shape[0] == constants.N_PANELS:
            for p_idx in range(constants.N_PANELS):
                if float(holding[p_idx]) > 0.5:
                    b_p = float(hd_arr[p_idx])
                    if math.isfinite(b_p) and abs(b_p) > 1e-6:
                        if logits_v is raw_logits:
                            logits_v = logits_v.copy()
                        logits_v[guards._PANEL_RELEASE_MASKS[p_idx]] += b_p
    if (
        s1_slot_prob is not None
        and float(s1_slot_gate) > 0.0
        and float(s1_slot_penalty) > 0.0
    ):
        gate = compute_s1_slot_confidence_gate(
            float(s1_slot_prob),
            slot_gate=s1_slot_gate,
            slot_gate_width=s1_slot_gate_width,
        )
        if gate < 1.0:
            pen = float(s1_slot_penalty) * (1.0 - gate)
            logits_v = logits_v.copy()
            logits_v[constants.IS_HOLD_START_CLASS] -= pen
            logits_v[guards._PURE_JUMP_CLASS] -= pen
    logits_v = guards.apply_short_hold_chain_guard(
        logits_v,
        generated,
        beats,
        t_idx,
        holding,
        penalty=hold_chain_penalty,
    )
    logits_v = guards.apply_same_panel_streak_guard(
        logits_v,
        generated,
        soft_start=(
            dr_cfg.streak_soft_start
            if drum_rep_active
            else guards.DEFAULT_STREAK_SOFT_START
        ),
        hard_cap=(
            dr_cfg.streak_hard_cap
            if drum_rep_active
            else guards.DEFAULT_STREAK_HARD_CAP
        ),
        penalty=streak_penalty,
    )
    if (
        drum_rep_active
        and dr_cfg.jack_bonus > 0.0
        and last_single_panel >= 0
        and float(holding[last_single_panel]) <= 0.5
    ):
        if logits_v is raw_logits:
            logits_v = logits_v.copy()
        logits_v[drum_repeat_guard.single_tap_code_for_panel(last_single_panel)] += (
            np.float32(dr_cfg.jack_bonus)
        )
    logits_v = fast_transitions.apply_fast_transition_guards(
        logits_v,
        generated,
        times_sec,
        t_idx,
        legal_mask=legal_mask if enforce_validity else None,
    )
    if float(crossover_penalty) != 0.0 and foot_state is not None:
        step_beat = (
            float(beats[t_idx])
            if beats is not None and 0 <= t_idx < int(beats.shape[0])
            else None
        )
        step_time = (
            float(times_sec[t_idx])
            if times_sec is not None and 0 <= t_idx < int(times_sec.shape[0])
            else None
        )
        logits_v = guards.apply_crossover_penalty(
            logits_v,
            foot_state,
            penalty=crossover_penalty,
            step_beat=step_beat,
            step_time_sec=step_time,
            legal_mask=legal_mask if float(crossover_penalty) < 0.0 else None,
            precomputed_crossed_mask=precomputed_crossed_mask,
        )
    if doublestep_penalty > 0.0 and foot_state is not None:
        ds_time = (
            float(times_sec[t_idx])
            if times_sec is not None and 0 <= t_idx < int(times_sec.shape[0])
            else None
        )
        logits_v = guards.apply_doublestep_penalty(
            logits_v,
            foot_state,
            penalty=doublestep_penalty,
            step_time_sec=ds_time,
        )
    if float(extreme_twist_penalty) > 0.0 and facing_state is not None:
        step_beat = (
            float(beats[t_idx])
            if beats is not None and 0 <= t_idx < int(beats.shape[0])
            else None
        )
        step_time = (
            float(times_sec[t_idx])
            if times_sec is not None and 0 <= t_idx < int(times_sec.shape[0])
            else None
        )
        logits_v = guards.apply_extreme_twist_penalty(
            logits_v,
            foot_state,
            facing_state,
            penalty=extreme_twist_penalty,
            step_beat=step_beat,
            step_time_sec=step_time,
        )
    logits_v = fourgram_guard.apply_fourgram_rep_penalty(logits_v, generated)
    logits_v = trill_guard.apply_trill_damping(logits_v, generated)
    logits_v = cycle_guard.apply_cycle_damping(logits_v, generated)
    if enforce_validity:
        assert legal_mask is not None
        logits_v = np.where(legal_mask, logits_v, -1e9)
    return logits_v


def finalize_step_choice(
    raw_logits: np.ndarray,
    *,
    generated: list[int],
    holding: np.ndarray,
    is_last_step: bool,
    rng: np.random.Generator,
    greedy: bool,
    temperature: float,
    top_p: float,
    kind_preserving_top_p: bool,
    hold_start_bias: float,
    enforce_validity: bool,
    repetition_penalty_base: float,
    beats: np.ndarray | None = None,
    t_idx: int = 0,
    hold_chain_penalty: float = guards.DEFAULT_HOLD_CHAIN_PENALTY,
    foot_state: hold_state.FootStanceState | None = None,
    times_sec: np.ndarray | None = None,
    crossover_penalty: float = 0.0,
    doublestep_penalty: float = 0.0,
    extreme_twist_penalty: float = 0.0,
    facing_state: guards.TorsoFacingState | playability.BioMechState | None = None,
    precomputed_legal_mask: np.ndarray | None = None,
    precomputed_crossed_mask: np.ndarray | None = None,
    streak_penalty: float = guards.DEFAULT_STREAK_PENALTY,
    note_kind_temperature: float = 1.0,
    s1_slot_prob: float | None = None,
    s1_slot_gate: float = 0.0,
    s1_slot_gate_width: float = DEFAULT_S1_SLOT_PROB_GATE_WIDTH,
    s1_slot_penalty: float = 0.0,
    s1_hold_prior_bias: float = 0.0,
    s1_hold_prior_jump_guard: str = DEFAULT_S1_HOLD_PRIOR_JUMP_GUARD,
    s1_hold_end_bias: float = 0.0,
    s1_jump_prior_bias: float = 0.0,
    s2a_logodds_kind_deltas: np.ndarray | None = None,
    s2a_posteriors: np.ndarray | None = None,
    s2a_kind_pool_weight: float = DEFAULT_S2A_POOL_WEIGHT,
    s2a_kind_pool_mode: str = DEFAULT_S2A_POOL_MODE,
    hold_dur_release_bias: np.ndarray | None = None,
    motif_chart: Any = None,
) -> int:
    """Apply repetition penalty, hold/playability penalties, legality mask, and sample one token."""
    logits_v = score_step_logits(
        raw_logits,
        generated=generated,
        holding=holding,
        is_last_step=is_last_step,
        hold_start_bias=hold_start_bias,
        enforce_validity=enforce_validity,
        repetition_penalty_base=repetition_penalty_base,
        beats=beats,
        t_idx=t_idx,
        hold_chain_penalty=hold_chain_penalty,
        foot_state=foot_state,
        times_sec=times_sec,
        crossover_penalty=crossover_penalty,
        doublestep_penalty=doublestep_penalty,
        extreme_twist_penalty=extreme_twist_penalty,
        facing_state=facing_state,
        precomputed_legal_mask=precomputed_legal_mask,
        precomputed_crossed_mask=precomputed_crossed_mask,
        streak_penalty=streak_penalty,
        s1_slot_prob=s1_slot_prob,
        s1_slot_gate=s1_slot_gate,
        s1_slot_gate_width=s1_slot_gate_width,
        s1_slot_penalty=s1_slot_penalty,
        s1_hold_prior_bias=s1_hold_prior_bias,
        s1_hold_prior_jump_guard=s1_hold_prior_jump_guard,
        s1_hold_end_bias=s1_hold_end_bias,
        s1_jump_prior_bias=s1_jump_prior_bias,
        s2a_logodds_kind_deltas=s2a_logodds_kind_deltas,
        s2a_posteriors=s2a_posteriors,
        s2a_kind_pool_weight=s2a_kind_pool_weight,
        s2a_kind_pool_mode=s2a_kind_pool_mode,
        hold_dur_release_bias=hold_dur_release_bias,
        motif_chart=motif_chart,
    )
    return decode.sample_from_logits(
        logits_v,
        rng,
        greedy=greedy,
        temperature=temperature,
        top_p=top_p,
        kind_preserving_top_p=kind_preserving_top_p,
        note_kind_temperature=note_kind_temperature,
    )
