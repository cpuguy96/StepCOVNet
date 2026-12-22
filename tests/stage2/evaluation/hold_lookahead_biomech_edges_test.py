from __future__ import annotations

import types
from typing import Any

import numpy as np
import pytest

from stepcovnet.stage2 import constants, playability
from stepcovnet.stage2.evaluation import hold_lookahead_biomech as bio


def test_lookahead_beam_config_validation_and_helpers() -> None:
    assert bio.is_default_beam_config(None)
    cfg = bio.build_beam_config_from_kwargs(
        beam_note_kind_temperature=0.8,
        trigger_kinds=True,
        diverse_kinds=True,
        biomech_weight=1.0,
        beam_motif_alpha=1.0,
    )
    assert not bio.is_default_beam_config(cfg)
    assert bio.resolve_row_beam_config(None, cfg) == cfg
    assert bio.resolve_row_beam_config({"lookahead_beam_config": cfg}, None) == cfg
    assert (
        bio.resolve_row_beam_config({"biomech_weight": 0.5}, None).biomech_weight == 0.5
    )

    bad_configs: tuple[dict[str, Any], ...] = (
        {"jump_trigger_lo": 0.8, "jump_trigger_hi": 0.2},
        {"diverse_kind_min_prob": 1.5},
        {"biomech_weight": -0.1},
        {"lambda_doublestep": -1.0},
        {"lambda_extreme_twist": -1.0},
        {"beam_motif_min_sim": 2.0},
    )
    for bad_kw in bad_configs:
        with pytest.raises(ValueError):
            bio.LookaheadBeamConfig(**bad_kw).validated()


def test_log_probs_diverse_kinds_biomech_and_motif_bonus() -> None:
    all_masked = np.full(constants.N_ARROW_CLASSES, -1e9, dtype=np.float64)
    np.testing.assert_array_equal(bio.log_probs_to_probs(all_masked), 0.0)
    lp = np.full(constants.N_ARROW_CLASSES, -5.0, dtype=np.float64)
    lp[64] = 2.0  # tap
    lp[65] = 1.9  # jump
    lp[128] = 1.8  # hold start
    lp[192] = 1.7  # release
    assert bio.raw_jump_probability(lp) > 0.0
    sorted_legal = np.argsort(-lp, kind="mergesort")
    next_hb = np.zeros(constants.N_ARROW_CLASSES, dtype=np.int64)
    next_hb[128] = 1
    next_hb[16] = 2
    cand_k2 = bio.select_diverse_kind_candidates(
        sorted_legal,
        lp,
        lp,
        beam_width=2,
        diverse_hold_states=True,
        next_hb_row=next_hb,
        min_kind_prob=0.05,
    )
    assert cand_k2.size == 2
    # Pure jump below min_kind_prob but jump-hold boosts jump_mass >= min_kind_prob
    lp_jh = np.full(constants.N_ARROW_CLASSES, -1e9, dtype=np.float64)
    lp_jh[64] = 1.0  # tap
    lp_jh[129] = 1.0  # jump-hold (is_jump=True, note_kind=hold_start)
    lp_jh[16] = 0.9  # tap
    cand_jh = bio.select_diverse_kind_candidates(
        np.array([64, 129, 16], dtype=np.int64),
        lp_jh,
        lp_jh,
        beam_width=2,
        diverse_hold_states=True,
        next_hb_row=next_hb,
        min_kind_prob=0.1,
    )
    assert 129 in cand_jh.tolist()

    # Fill remaining slots with diverse_hold_states=True reaching k (258, 259->269)
    cand_fill = bio.select_diverse_kind_candidates(
        np.array([64, 16, 4, 1], dtype=np.int64),
        lp,
        lp,
        beam_width=2,
        diverse_hold_states=True,
        next_hb_row=next_hb,
        min_kind_prob=0.99,
    )
    assert cand_fill.size == 2
    # Fewer legal candidates than beam_width exhausts fallback loop (260->269)
    cand_short = bio.select_diverse_kind_candidates(
        np.array([64], dtype=np.int64),
        lp,
        lp,
        beam_width=3,
        diverse_hold_states=False,
        next_hb_row=next_hb,
        min_kind_prob=0.99,
    )
    assert cand_short.size == 1

    # compute_biomech_reward zero weight and all 5 flags
    trans_all = playability.BioMechTransition(
        doublestep=True,
        fast_jack=True,
        candle=True,
        fast_crossover=True,
        extreme_twist=True,
    )
    assert bio.compute_biomech_reward(trans_all, bio.LookaheadBeamConfig()) == 0.0
    cfg_bio = bio.LookaheadBeamConfig(biomech_weight=1.0)
    assert bio.compute_biomech_reward(trans_all, cfg_bio) == pytest.approx(
        -(
            bio.DEFAULT_BIO_LAMBDA_DOUBLESTEP
            + bio.DEFAULT_BIO_LAMBDA_FAST_JACK
            + bio.DEFAULT_BIO_LAMBDA_CANDLE
            + bio.DEFAULT_BIO_LAMBDA_FAST_CROSSOVER
            + bio.DEFAULT_BIO_LAMBDA_EXTREME_TWIST
        )
    )
    st, r = bio.step_biomech_and_reward(None, 64, beat=0.0, time_sec=0.0, cfg=cfg_bio)
    assert st is not None and r <= 0.0
    warm = bio.build_initial_biomech_state(
        [64, 16],
        np.array([0.0, 0.5]),
        np.array([0.0, 0.25]),
        max_lookback=1,
    )
    assert warm is not None

    # resolve_beam_motif_bonus: disabled, exception fallback, and zero/positive bonus
    assert bio.resolve_beam_motif_bonus(
        0, [], lp, None, None, bio.LookaheadBeamConfig()
    ) == (None, 0.0)
    cfg_m = bio.LookaheadBeamConfig(beam_motif_alpha=2.0, beam_motif_min_sim=0.5)

    def _boom_motif(**_kw: object) -> object:
        raise ValueError("missing motif")

    assert bio.resolve_beam_motif_bonus(
        0, [], lp, None, types.SimpleNamespace(get_motif_index=_boom_motif), cfg_m
    ) == (None, 0.0)
    from stepcovnet.stage2 import motif

    m_idx = motif.CausalMotifIndex(
        match_idx=np.array([-1, -1, 0], dtype=np.int64),
        match_sim=np.array([0.0, 0.0, 0.99], dtype=np.float32),
        match_beat_lag=np.zeros((3,), dtype=np.float32),
        cand_idx=np.array([[-1], [-1], [0]], dtype=np.int64),
        cand_sim=np.array([[0.0], [0.0], [0.99]], dtype=np.float32),
        cand_beat_lag=np.zeros((3, 1), dtype=np.float32),
    )
    ch_m = types.SimpleNamespace(get_motif_index=lambda **_kw: m_idx)
    assert bio.resolve_beam_motif_bonus(0, [], lp, None, ch_m, cfg_m) == (None, 0.0)
    tgt, bon = bio.resolve_beam_motif_bonus(
        2, [64, 16], lp, np.ones(256, dtype=bool), ch_m, cfg_m
    )
    assert tgt == 64 and bon > 0.0

    # Replace jump_trigger-only slot when len(reserved) == k and jump_lut not yet in reserved
    lp_rep = np.full(constants.N_ARROW_CLASSES, -1e9, dtype=np.float64)
    lp_rep[64] = 2.0  # tap
    lp_rep[128] = 1.9  # hold start
    lp_rep[65] = 0.0  # pure jump
    cand_rep = bio.select_diverse_kind_candidates(
        np.array([64, 128, 65], dtype=np.int64),
        lp_rep,
        np.array(
            [
                0.4 if i == 64 else (0.3 if i == 65 else (0.3 if i == 128 else -1e9))
                for i in range(256)
            ]
        ),
        beam_width=2,
        diverse_hold_states=False,
        next_hb_row=next_hb,
        min_kind_prob=0.1,
    )
    assert cand_rep.size == 2
    # Cover diverse_hold_states=True where all remaining candidates share seen_hb (251, 258->259)
    # and pure jump fallback replacing reserved[-1] (233->245) + len(reserved) == k (259->269)
    lp_same_hb = np.full(constants.N_ARROW_CLASSES, -1e9, dtype=np.float64)
    lp_same_hb[64] = 2.0
    lp_same_hb[16] = 1.9
    lp_same_hb[4] = 1.8
    cand_sh = bio.select_diverse_kind_candidates(
        np.array([64, 16, 4], dtype=np.int64),
        lp_same_hb,
        lp_same_hb,
        beam_width=2,
        diverse_hold_states=True,
        next_hb_row=np.zeros(constants.N_ARROW_CLASSES, dtype=np.int64),
        min_kind_prob=0.1,
    )
    assert cand_sh.size == 2
    # jump_mass >= min_kind_prob with no legal jump in sorted_legal (233->245)
    lp_nomatch = np.full(constants.N_ARROW_CLASSES, -1e9, dtype=np.float64)
    lp_nomatch[64] = 1.0
    lp_nomatch[128] = 1.0
    cand_nm = bio.select_diverse_kind_candidates(
        np.array([64, 128], dtype=np.int64),
        lp_nomatch,
        np.array(
            [2.0 if i == 65 else (1.0 if i in (64, 128) else -1e9) for i in range(256)]
        ),
        beam_width=2,
        diverse_hold_states=False,
        next_hb_row=np.zeros(constants.N_ARROW_CLASSES, dtype=np.int64),
        min_kind_prob=0.1,
    )
    assert cand_nm.size == 2
