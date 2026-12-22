"""Phase 1F lookahead beam scoring options, O(1) biomechanics, and Klein-4 motif critic."""

from __future__ import annotations

import dataclasses
import math
from collections.abc import Sequence
from typing import Any

import numpy as np

from stepcovnet.stage2 import constants, playability
from stepcovnet.stage2.evaluation import motif_prior, sampling

DEFAULT_JUMP_TRIGGER_LO: float = 0.20
DEFAULT_JUMP_TRIGGER_HI: float = 0.80
DEFAULT_DIVERSE_KIND_MIN_PROB: float = 0.12

DEFAULT_BIO_LAMBDA_DOUBLESTEP: float = 1.0
DEFAULT_BIO_LAMBDA_FAST_JACK: float = 0.5
DEFAULT_BIO_LAMBDA_CANDLE: float = 0.10
DEFAULT_BIO_LAMBDA_FAST_CROSSOVER: float = 0.25
DEFAULT_BIO_LAMBDA_EXTREME_TWIST: float = 0.75


@dataclasses.dataclass(frozen=True)
class LookaheadBeamConfig:
    """Optional Phase 1F lookahead scoring knobs (all off by default for parity).

    Attributes:
        beam_note_kind_temperature: Optional un-crushed ``T_nk`` applied solely
            inside lookahead beam scoring (``None`` reuses caller ``T_nk``).
        trigger_kinds: When True, trigger lookahead on either hold-state
            divergence OR raw jump probability in ``[jump_trigger_lo, jump_trigger_hi]``.
        jump_trigger_lo: Lower bound of raw jump probability trigger band.
        jump_trigger_hi: Upper bound of raw jump probability trigger band.
        diverse_kinds: When True, reserve top-1 legal candidate for each note
            kind in ``(tap, jump, hold_start, release_only)`` with raw
            probability ``>= diverse_kind_min_prob``.
        diverse_kind_min_prob: Minimum raw note-kind probability for reservation.
        biomech_weight: Scale ``w_bio >= 0`` for additive O(1) ``R_bio`` penalty.
        lambda_doublestep: Penalty per doublestep inside ``R_bio``.
        lambda_fast_jack: Penalty per fast same-panel jack inside ``R_bio``.
        lambda_candle: Penalty per candle triple inside ``R_bio``.
        lambda_fast_crossover: Penalty per fast crossover (``dt < 0.18s``) inside ``R_bio``.
        lambda_extreme_twist: Penalty per involuntary extreme twist (``>= 225°``
            without continuing a smooth 45°/90° spin or ±90° sideways unwind)
            inside ``R_bio``.
        beam_motif_alpha: Scale ``alpha_m >= 0`` for additive in-beam Klein-4
            audio self-similarity bonus ``R_motif``.
        beam_motif_min_sim: Minimum cosine phrase similarity for ``R_motif``.
    """

    beam_note_kind_temperature: float | None = None
    trigger_kinds: bool = False
    jump_trigger_lo: float = DEFAULT_JUMP_TRIGGER_LO
    jump_trigger_hi: float = DEFAULT_JUMP_TRIGGER_HI
    diverse_kinds: bool = False
    diverse_kind_min_prob: float = DEFAULT_DIVERSE_KIND_MIN_PROB
    biomech_weight: float = 0.0
    lambda_doublestep: float = DEFAULT_BIO_LAMBDA_DOUBLESTEP
    lambda_fast_jack: float = DEFAULT_BIO_LAMBDA_FAST_JACK
    lambda_candle: float = DEFAULT_BIO_LAMBDA_CANDLE
    lambda_fast_crossover: float = DEFAULT_BIO_LAMBDA_FAST_CROSSOVER
    lambda_extreme_twist: float = DEFAULT_BIO_LAMBDA_EXTREME_TWIST
    beam_motif_alpha: float = 0.0
    beam_motif_min_sim: float = motif_prior.DEFAULT_MOTIF_PRIOR_MIN_SIM

    @property
    def uses_raw_log_probs(self) -> bool:
        """Return True when trigger or root selection needs un-tempered logits."""
        return (
            self.trigger_kinds
            or self.diverse_kinds
            or self.beam_note_kind_temperature is not None
        )

    @property
    def uses_biomech(self) -> bool:
        """Return True when incremental O(1) ``R_bio`` scoring is active."""
        return float(self.biomech_weight) > 0.0

    @property
    def uses_beam_motif(self) -> bool:
        """Return True when additive in-beam Klein-4 ``R_motif`` is active."""
        return float(self.beam_motif_alpha) > 0.0

    def resolve_beam_t_nk(self, fallback_t_nk: float) -> float:
        """Return the ``note_kind_temperature`` to use inside the beam."""
        if self.beam_note_kind_temperature is None:
            return float(fallback_t_nk)
        return float(self.beam_note_kind_temperature)

    def validated(self) -> LookaheadBeamConfig:
        """Return a validated copy, raising ``ValueError`` on invalid knobs."""
        beam_t_nk = (
            sampling.validate_note_kind_temperature(self.beam_note_kind_temperature)
            if self.beam_note_kind_temperature is not None
            else None
        )
        lo = float(self.jump_trigger_lo)
        hi = float(self.jump_trigger_hi)
        if not (math.isfinite(lo) and math.isfinite(hi) and 0.0 <= lo <= hi <= 1.0):
            raise ValueError(
                f"jump_trigger range must satisfy 0 <= lo <= hi <= 1, got ({lo!r}, {hi!r})"
            )
        min_p = float(self.diverse_kind_min_prob)
        if not (math.isfinite(min_p) and 0.0 <= min_p <= 1.0):
            raise ValueError(
                f"diverse_kind_min_prob must be finite in [0, 1], got {min_p!r}"
            )
        w_bio = float(self.biomech_weight)
        if not math.isfinite(w_bio) or w_bio < 0.0:
            raise ValueError(f"biomech_weight must be finite and >= 0.0, got {w_bio!r}")
        for name, val in (
            ("lambda_doublestep", self.lambda_doublestep),
            ("lambda_fast_jack", self.lambda_fast_jack),
            ("lambda_candle", self.lambda_candle),
            ("lambda_fast_crossover", self.lambda_fast_crossover),
            ("lambda_extreme_twist", self.lambda_extreme_twist),
        ):
            fv = float(val)
            if not math.isfinite(fv) or fv < 0.0:
                raise ValueError(f"{name} must be finite and >= 0.0, got {val!r}")
        alpha_m = motif_prior.validate_motif_prior_alpha(self.beam_motif_alpha)
        min_sim = float(self.beam_motif_min_sim)
        if not (math.isfinite(min_sim) and 0.0 <= min_sim <= 1.0):
            raise ValueError(
                f"beam_motif_min_sim must be finite in [0, 1], got {min_sim!r}"
            )
        return dataclasses.replace(
            self,
            beam_note_kind_temperature=beam_t_nk,
            trigger_kinds=bool(self.trigger_kinds),
            jump_trigger_lo=lo,
            jump_trigger_hi=hi,
            diverse_kinds=bool(self.diverse_kinds),
            diverse_kind_min_prob=min_p,
            biomech_weight=w_bio,
            lambda_doublestep=float(self.lambda_doublestep),
            lambda_fast_jack=float(self.lambda_fast_jack),
            lambda_candle=float(self.lambda_candle),
            lambda_fast_crossover=float(self.lambda_fast_crossover),
            lambda_extreme_twist=float(self.lambda_extreme_twist),
            beam_motif_alpha=alpha_m,
            beam_motif_min_sim=min_sim,
        )


def log_probs_to_probs(log_probs: np.ndarray) -> np.ndarray:
    """Convert 1D masked log-probabilities to normalized float64 probabilities."""
    lp = np.asarray(log_probs, dtype=np.float64)
    valid = np.isfinite(lp) & (lp > -1e8)
    if not np.any(valid):
        return np.zeros((lp.shape[0],), dtype=np.float64)
    max_v = float(np.max(lp[valid]))
    probs = np.zeros((lp.shape[0],), dtype=np.float64)
    probs[valid] = np.exp(np.clip(lp[valid] - max_v, -80.0, 0.0))
    total = float(probs.sum())
    probs /= total
    return probs


def raw_jump_probability(log_probs: np.ndarray) -> float:
    """Compute total legal probability mass on jump classes (``>= 2`` pressed)."""
    probs = log_probs_to_probs(log_probs)
    return float(np.sum(probs[constants.IS_JUMP_CLASS]))


def select_diverse_kind_candidates(
    sorted_legal: np.ndarray,
    log_probs: np.ndarray,
    raw_log_probs: np.ndarray | None,
    *,
    beam_width: int,
    diverse_hold_states: bool,
    next_hb_row: np.ndarray,
    min_kind_prob: float = DEFAULT_DIVERSE_KIND_MIN_PROB,
) -> np.ndarray:
    """Reserve top-1 legal candidate per eligible note kind, then fill to ``K``.

    Guarantees that any note kind in ``(tap, jump, hold_start, release_only)``
    with raw probability mass ``>= min_kind_prob`` keeps its top-scoring legal
    action in the root beam when ``beam_width >= 4`` (including cold-start jumps
    even when ``log_probs`` are heavily tempered).

    Args:
        sorted_legal: Legal arrow IDs sorted descending by ``log_probs`` using
            stable ``mergesort``.
        log_probs: 1D float64 beam log-probabilities of shape ``(256,)``.
        raw_log_probs: Optional un-tempered float64 log-probabilities for kind
            eligibility gating (defaults to ``log_probs``).
        beam_width: Maximum number of root candidates ``K >= 1``.
        diverse_hold_states: When True, fill remaining slots preferring unseen
            next hold bitmasks first.
        next_hb_row: 1D int64 next-hold-bitmask lookup row for current state.
        min_kind_prob: Minimum raw kind probability to reserve a slot.

    Returns:
        1D int64 array of up to ``beam_width`` candidate IDs ordered descending
        by ``log_probs`` with deterministic ``mergesort`` tie-breaking.
    """
    k = max(1, int(beam_width))
    raw_probs = log_probs_to_probs(
        raw_log_probs if raw_log_probs is not None else log_probs
    )
    kind_masses = sampling.NOTE_KIND_MASK_MAT @ raw_probs
    jump_mass = float(np.sum(raw_probs[constants.IS_JUMP_CLASS]))
    eligible_kinds: set[int] = {
        ki for ki in range(4) if float(kind_masses[ki]) >= float(min_kind_prob)
    }

    reserved: list[int] = []
    reserved_set: set[int] = set()
    seen_kinds: set[int] = set()
    has_jump = False
    kind_lut = constants.ARROW_TO_NOTE_KIND
    jump_lut = constants.IS_JUMP_CLASS

    for code_np in sorted_legal:
        code = int(code_np)
        ki = int(kind_lut[code])
        if ki in eligible_kinds and ki not in seen_kinds:
            seen_kinds.add(ki)
            reserved.append(code)
            reserved_set.add(code)
            if bool(jump_lut[code]):
                has_jump = True
            if len(reserved) >= k:
                break

    # If jump mass came mostly from jump-holds (>= 2 pressed with a hold start)
    # and pure jumps fell below min_kind_prob, ensure the top legal jump survives.
    if (
        not has_jump
        and jump_mass >= float(min_kind_prob)
        and (len(reserved) < k or k >= 2)
    ):
        for code_np in sorted_legal:
            code = int(code_np)
            if bool(jump_lut[code]) and code not in reserved_set:
                if len(reserved) >= k:
                    # Drop the lowest-scoring non-tap reserved entry only if needed.
                    reserved[-1] = code
                    reserved_set.add(code)
                else:
                    reserved.append(code)
                    reserved_set.add(code)
                break

    if len(reserved) < k:
        seen_hb = {int(next_hb_row[c]) for c in reserved}
        if diverse_hold_states:
            for code_np in sorted_legal:
                code = int(code_np)
                if code in reserved_set:
                    continue
                nh = int(next_hb_row[code])
                if nh not in seen_hb:
                    seen_hb.add(nh)
                    reserved.append(code)
                    reserved_set.add(code)
                    if len(reserved) >= k:
                        break
        if len(reserved) < k:
            for code_np in sorted_legal:
                code = int(code_np)
                if code in reserved_set:
                    continue
                reserved.append(code)
                reserved_set.add(code)
                if len(reserved) >= k:
                    break

    cand = np.asarray(reserved, dtype=np.int64)
    order = np.argsort(-log_probs[cand], kind="mergesort")
    return cand[order].astype(np.int64)


def compute_biomech_reward(
    trans: playability.BioMechTransition,
    cfg: LookaheadBeamConfig,
) -> float:
    """Compute additive O(1) biomechanical log-score delta ``R_bio <= 0``."""
    w = float(cfg.biomech_weight)
    if w <= 0.0:
        return 0.0
    penalty = 0.0
    if trans.doublestep:
        penalty += float(cfg.lambda_doublestep)
    if trans.fast_jack:
        penalty += float(cfg.lambda_fast_jack)
    if trans.candle:
        penalty += float(cfg.lambda_candle)
    if trans.fast_crossover:
        penalty += float(cfg.lambda_fast_crossover)
    if trans.extreme_twist:
        penalty += float(cfg.lambda_extreme_twist)
    return -w * penalty


def step_biomech_and_reward(
    bio_state: playability.BioMechState | None,
    action_code: int,
    *,
    beat: float | None,
    time_sec: float | None,
    cfg: LookaheadBeamConfig,
) -> tuple[playability.BioMechState | None, float]:
    """Advance ``bio_state`` by ``action_code`` and return ``(next_state, R_bio)``."""
    if not cfg.uses_biomech:
        if bio_state is None:
            return None, 0.0
        nxt, _ = playability.step_biomech_transition(
            bio_state,
            action_code,
            beat=beat,
            time_sec=time_sec,
        )
        return nxt, 0.0
    cur = playability.BioMechState() if bio_state is None else bio_state
    nxt, trans = playability.step_biomech_transition(
        cur,
        action_code,
        beat=beat,
        time_sec=time_sec,
    )
    return nxt, compute_biomech_reward(trans, cfg)


def resolve_beam_motif_bonus(
    t_idx: int,
    generated: Sequence[int],
    scores_row: np.ndarray,
    legal_mask: np.ndarray | None,
    chart: Any,
    cfg: LookaheadBeamConfig,
) -> tuple[int | None, float]:
    """Resolve additive in-beam Klein-4 motif bonus ``(target_code, bonus)``."""
    if (
        not cfg.uses_beam_motif
        or chart is None
        or not callable(getattr(chart, "get_motif_index", None))
    ):
        return None, 0.0
    try:
        motif_index = chart.get_motif_index(
            min_lag_beats=motif_prior.DEFAULT_MOTIF_PRIOR_MIN_LAG_BEATS,
            min_sim=float(cfg.beam_motif_min_sim),
            top_k=motif_prior.DEFAULT_MOTIF_PRIOR_TOP_K,
        )
    except (FileNotFoundError, OSError, ValueError, RuntimeError):
        return None, 0.0
    target_code, bonus, _lock = motif_prior.compute_motif_step_bonus(
        t_idx,
        generated,
        scores_row,
        legal_mask,
        motif_index,
        alpha=float(cfg.beam_motif_alpha),
        min_sim=float(cfg.beam_motif_min_sim),
    )
    if target_code is None or bonus <= 0.0:
        return None, 0.0
    return int(target_code), float(bonus)


def build_initial_biomech_state(
    generated: Sequence[int],
    beats: np.ndarray | None,
    times_sec: np.ndarray | None,
    *,
    max_lookback: int | None = None,
) -> playability.BioMechState:
    """Reconstruct a warm ``BioMechState`` from ``generated``.

    Args:
        generated: Prior arrow codes ``0..t-1``.
        beats: Optional beat position array aligned with ``generated``.
        times_sec: Optional timestamp array aligned with ``generated``.
        max_lookback: Optional suffix length cap (``None`` replays full history
            for exact parity with :func:`playability.analyze_choreography`,
            including long active holds).

    Returns:
        Reconstructed immutable :class:`playability.BioMechState`.
    """
    n_gen = len(generated)
    if n_gen == 0:
        return playability.BioMechState()
    start = 0 if max_lookback is None else max(0, n_gen - max(1, int(max_lookback)))
    st = playability.BioMechState()
    for i in range(start, n_gen):
        b = float(beats[i]) if (beats is not None and i < int(beats.shape[0])) else None
        ts = (
            float(times_sec[i])
            if (times_sec is not None and i < int(times_sec.shape[0]))
            else None
        )
        st, _ = playability.step_biomech_transition(
            st, int(generated[i]), beat=b, time_sec=ts
        )
    return st


def resolve_row_beam_config(
    rd: dict[str, Any] | None,
    default_cfg: LookaheadBeamConfig | None,
) -> LookaheadBeamConfig:
    """Resolve a validated :class:`LookaheadBeamConfig` with optional row overrides."""
    base = LookaheadBeamConfig() if default_cfg is None else default_cfg
    if rd is None:
        return base.validated()
    if "lookahead_beam_config" in rd and rd["lookahead_beam_config"] is not None:
        return rd["lookahead_beam_config"].validated()
    return dataclasses.replace(
        base,
        beam_note_kind_temperature=rd.get(
            "beam_note_kind_temperature", base.beam_note_kind_temperature
        ),
        trigger_kinds=bool(rd.get("trigger_kinds", base.trigger_kinds)),
        jump_trigger_lo=float(rd.get("jump_trigger_lo", base.jump_trigger_lo)),
        jump_trigger_hi=float(rd.get("jump_trigger_hi", base.jump_trigger_hi)),
        diverse_kinds=bool(rd.get("diverse_kinds", base.diverse_kinds)),
        diverse_kind_min_prob=float(
            rd.get("diverse_kind_min_prob", base.diverse_kind_min_prob)
        ),
        biomech_weight=float(rd.get("biomech_weight", base.biomech_weight)),
        lambda_doublestep=float(rd.get("lambda_doublestep", base.lambda_doublestep)),
        lambda_fast_jack=float(rd.get("lambda_fast_jack", base.lambda_fast_jack)),
        lambda_candle=float(rd.get("lambda_candle", base.lambda_candle)),
        lambda_fast_crossover=float(
            rd.get("lambda_fast_crossover", base.lambda_fast_crossover)
        ),
        lambda_extreme_twist=float(
            rd.get("lambda_extreme_twist", base.lambda_extreme_twist)
        ),
        beam_motif_alpha=float(rd.get("beam_motif_alpha", base.beam_motif_alpha)),
        beam_motif_min_sim=float(rd.get("beam_motif_min_sim", base.beam_motif_min_sim)),
    ).validated()


def build_beam_config_from_kwargs(
    *,
    beam_note_kind_temperature: float | None = None,
    trigger_kinds: bool = False,
    jump_trigger_lo: float = DEFAULT_JUMP_TRIGGER_LO,
    jump_trigger_hi: float = DEFAULT_JUMP_TRIGGER_HI,
    diverse_kinds: bool = False,
    diverse_kind_min_prob: float = DEFAULT_DIVERSE_KIND_MIN_PROB,
    biomech_weight: float = 0.0,
    beam_motif_alpha: float = 0.0,
    beam_motif_min_sim: float = motif_prior.DEFAULT_MOTIF_PRIOR_MIN_SIM,
) -> LookaheadBeamConfig:
    """Construct and validate a :class:`LookaheadBeamConfig` from flat kwargs."""
    return LookaheadBeamConfig(
        beam_note_kind_temperature=beam_note_kind_temperature,
        trigger_kinds=trigger_kinds,
        jump_trigger_lo=jump_trigger_lo,
        jump_trigger_hi=jump_trigger_hi,
        diverse_kinds=diverse_kinds,
        diverse_kind_min_prob=diverse_kind_min_prob,
        biomech_weight=biomech_weight,
        beam_motif_alpha=beam_motif_alpha,
        beam_motif_min_sim=beam_motif_min_sim,
    ).validated()


def is_default_beam_config(cfg: LookaheadBeamConfig | None) -> bool:
    """Return True when ``cfg`` is ``None`` or keeps every Phase 1F knob disabled."""
    if cfg is None:
        return True
    return (
        cfg.beam_note_kind_temperature is None
        and not cfg.trigger_kinds
        and not cfg.diverse_kinds
        and float(cfg.biomech_weight) <= 0.0
        and float(cfg.beam_motif_alpha) <= 0.0
    )


__all__ = [
    "DEFAULT_BIO_LAMBDA_CANDLE",
    "DEFAULT_BIO_LAMBDA_DOUBLESTEP",
    "DEFAULT_BIO_LAMBDA_EXTREME_TWIST",
    "DEFAULT_BIO_LAMBDA_FAST_CROSSOVER",
    "DEFAULT_BIO_LAMBDA_FAST_JACK",
    "DEFAULT_DIVERSE_KIND_MIN_PROB",
    "DEFAULT_JUMP_TRIGGER_HI",
    "DEFAULT_JUMP_TRIGGER_LO",
    "LookaheadBeamConfig",
    "build_beam_config_from_kwargs",
    "build_initial_biomech_state",
    "compute_biomech_reward",
    "is_default_beam_config",
    "log_probs_to_probs",
    "raw_jump_probability",
    "resolve_beam_motif_bonus",
    "resolve_row_beam_config",
    "select_diverse_kind_candidates",
    "step_biomech_and_reward",
]
