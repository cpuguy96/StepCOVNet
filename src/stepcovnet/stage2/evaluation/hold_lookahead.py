"""Constrained hold-state lookahead DP and Minimum Bayes Risk (MBR) decoding."""

from __future__ import annotations

from stepcovnet.stage2.evaluation import hold_lookahead_biomech
from stepcovnet.stage2.evaluation.hold_lookahead_batched import (
    resolve_batched_lookahead_choices,
)
from stepcovnet.stage2.evaluation.hold_lookahead_core import (
    NEXT_HOLD_BITS_LUT,
    aggregate_mbr_or_map,
    array_from_hold_bits,
    decode_logits_constrained_hold_mbr,
    hold_bits_from_array,
    log_softmax_legal,
    select_lookahead_candidates,
    should_trigger_lookahead,
)
from stepcovnet.stage2.evaluation.hold_lookahead_single import (
    resolve_single_lookahead_choice,
)
from stepcovnet.stage2.evaluation.hold_lookahead_state import (
    gather_freerun_cache,
    select_lookahead_surrogate_members,
    validate_hold_lookahead_top_m,
)

LookaheadBeamConfig = hold_lookahead_biomech.LookaheadBeamConfig

__all__ = [
    "LookaheadBeamConfig",
    "NEXT_HOLD_BITS_LUT",
    "aggregate_mbr_or_map",
    "array_from_hold_bits",
    "decode_logits_constrained_hold_mbr",
    "gather_freerun_cache",
    "hold_bits_from_array",
    "log_softmax_legal",
    "resolve_batched_lookahead_choices",
    "resolve_single_lookahead_choice",
    "select_lookahead_candidates",
    "select_lookahead_surrogate_members",
    "should_trigger_lookahead",
    "validate_hold_lookahead_top_m",
]
