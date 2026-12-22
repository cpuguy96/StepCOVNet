from __future__ import annotations

import types

import numpy as np
import pytest

from stepcovnet.stage2 import constants, motif
from stepcovnet.stage2.evaluation import hold_lookahead_biomech as bio
from stepcovnet.stage2.evaluation import hold_lookahead_core as core


def test_core_log_softmax_candidates_trigger_and_mbr_edges() -> None:
    # 2D log_softmax_legal with note_kind_temperature != 1.0 + fallback zero factored sum
    l2d = np.zeros((2, constants.N_ARROW_CLASSES), dtype=np.float32)
    l2d[0, 64] = 2.0
    l2d[1, 16] = 2.0
    out_2d = core.log_softmax_legal(
        l2d, np.ones_like(l2d, dtype=bool), note_kind_temperature=0.5
    )
    assert out_2d.shape == (2, constants.N_ARROW_CLASSES)
    from unittest import mock

    probs_tap = np.zeros(constants.N_ARROW_CLASSES, dtype=np.float64)
    probs_tap[64] = 1.0
    bad_mask = np.zeros_like(core.sampling.NOTE_KIND_MASK_MAT)
    bad_mask[4, 64] = 1.0
    with mock.patch.object(core.sampling, "NOTE_KIND_MASK_MAT", bad_mask):
        assert core._apply_note_kind_temp_1d(probs_tap, 0.5) is probs_tap
    assert (
        core._apply_note_kind_temp_1d(np.zeros(constants.N_ARROW_CLASSES), 0.5).sum()
        == 0.0
    )

    # Empty legal_mask fallback (line 152)
    lp = np.zeros(constants.N_ARROW_CLASSES, dtype=np.float64)
    lp[4] = 1.0
    assert core.select_lookahead_candidates(
        lp, np.zeros(constants.N_ARROW_CLASSES, dtype=bool), 0, beam_width=2
    ).tolist() == [4]

    # diverse_hold_states loop hitting break & non-break
    assert (
        core.select_lookahead_candidates(
            lp,
            np.ones(constants.N_ARROW_CLASSES, dtype=bool),
            0,
            beam_width=100,
            diverse_hold_states=True,
        ).size
        <= 16
    )

    # should_trigger_lookahead: is_last_step, no hold divergence
    cands_same = np.array([64, 16], dtype=np.int64)
    assert not core.should_trigger_lookahead(lp, cands_same, 0, is_last_step=True)
    assert not core.should_trigger_lookahead(lp, cands_same, 0, is_last_step=False)

    # aggregate_mbr_or_map empty path_scores
    assert (
        core.aggregate_mbr_or_map(np.empty(0), np.empty(0, dtype=np.int64), cands_same)
        == 64
    )

    # _precompute_chart_step_logprobs with hold_start_bias, s1_hold_start_probs (none & guard), note_kind_temperature != 1.0
    logits_4 = np.zeros((4, constants.N_ARROW_CLASSES), dtype=np.float32)
    logits_4[:, 64] = 2.0
    logits_4[:, 128] = 1.9
    probs_s1 = np.array([0.5, 0.9, 0.9, 0.9], dtype=np.float32)
    pre_none = core._precompute_chart_step_logprobs(
        logits_4,
        hold_start_bias=0.5,
        s1_hold_start_probs=probs_s1,
        s1_hold_prior_alpha=1.0,
        s1_hold_prior_center=0.5,
        note_kind_temperature=0.7,
        s1_hold_prior_jump_guard="none",
    )
    pre_guard = core._precompute_chart_step_logprobs(
        logits_4,
        hold_start_bias=0.5,
        s1_hold_start_probs=probs_s1,
        s1_hold_prior_alpha=1.0,
        s1_hold_prior_center=0.2,
        note_kind_temperature=1.0,
        s1_hold_prior_jump_guard="scale_non_jump",
    )
    assert pre_none.shape == pre_guard.shape == logits_4.shape


def test_decode_logits_constrained_hold_mbr_validation_beam_cfg_and_motif() -> None:
    with pytest.raises(ValueError, match="shape"):
        core.decode_logits_constrained_hold_mbr(np.zeros((2, 10), dtype=np.float32))
    assert (
        core.decode_logits_constrained_hold_mbr(
            np.zeros((0, constants.N_ARROW_CLASSES), dtype=np.float32)
        ).size
        == 0
    )

    logits = np.full((5, constants.N_ARROW_CLASSES), -5.0, dtype=np.float32)
    logits[:, 64] = 2.0
    logits[:, 128] = 1.9
    logits[:, 65] = 1.8
    logits[:, 192] = 1.5
    m_idx = motif.CausalMotifIndex(
        match_idx=np.array([-1, -1, 0, 1, 2], dtype=np.int64),
        match_sim=np.array([0.0, 0.0, 0.95, 0.95, 0.95], dtype=np.float32),
        match_beat_lag=np.zeros((5,), dtype=np.float32),
        cand_idx=np.array([[-1], [-1], [0], [1], [2]], dtype=np.int64),
        cand_sim=np.array([[0.0], [0.0], [0.95], [0.95], [0.95]], dtype=np.float32),
        cand_beat_lag=np.zeros((5, 1), dtype=np.float32),
    )
    ch_m = types.SimpleNamespace(get_motif_index=lambda **_kw: m_idx)
    cfg = bio.LookaheadBeamConfig(
        beam_note_kind_temperature=0.8,
        trigger_kinds=True,
        diverse_kinds=True,
        biomech_weight=0.5,
        beam_motif_alpha=1.0,
        beam_motif_min_sim=0.5,
    )
    out = core.decode_logits_constrained_hold_mbr(
        logits,
        horizon=2,
        beam_width=3,
        use_marginal=True,
        margin_gate=0.0,
        diverse_hold_states=True,
        beats=np.linspace(0.0, 2.0, 5),
        times_sec=np.linspace(0.0, 1.0, 5),
        beam_config=cfg,
        motif_chart=ch_m,
    )
    assert out.shape == (5,)
    # Non-triggered beam_cfg step + horizon=0 greedy path
    out_nt = core.decode_logits_constrained_hold_mbr(
        logits[:2],
        horizon=1,
        beam_width=2,
        margin_gate=0.0,
        note_kind_temperature=0.8,
        beam_config=bio.LookaheadBeamConfig(biomech_weight=0.5),
    )
    assert out_nt.shape == (2,)
    # Fast path with flat_s.size <= cap (beam_width=2, use_marginal=True, streak_penalty=0.0)
    out_fast = core.decode_logits_constrained_hold_mbr(
        logits[:3],
        horizon=2,
        beam_width=2,
        use_marginal=True,
        margin_gate=0.0,
        streak_penalty=0.0,
    )
    assert out_fast.shape == (3,)
    # Non-triggered lookahead (560): top-2 candidates are both taps (no hold divergence)
    logits_taps = np.full((3, constants.N_ARROW_CLASSES), -5.0, dtype=np.float32)
    logits_taps[:, 64] = 2.0
    logits_taps[:, 16] = 1.9
    out_gate = core.decode_logits_constrained_hold_mbr(
        logits_taps,
        horizon=2,
        beam_width=2,
        margin_gate=10.0,
        streak_penalty=0.0,
        beam_config=bio.LookaheadBeamConfig(
            beam_note_kind_temperature=0.8,
            trigger_kinds=False,
        ),
    )
    assert out_gate.shape == (3,)
    # Fast path with beam_note_kind_temperature != 1.0 & trigger_kinds=True hits raw_base_lps (475)
    out_raw_bp = core.decode_logits_constrained_hold_mbr(
        logits[:3],
        horizon=2,
        beam_width=2,
        margin_gate=0.0,
        streak_penalty=0.0,
        beam_config=bio.LookaheadBeamConfig(
            beam_note_kind_temperature=0.8,
            trigger_kinds=True,
        ),
    )
    assert out_raw_bp.shape == (3,)
    # Non-fast path with biomech-only (need_gen_hist=False, has_hist_penalties=False, uses_biomech=True)
    out_bio_only = core.decode_logits_constrained_hold_mbr(
        logits[:4],
        horizon=2,
        beam_width=2,
        margin_gate=0.0,
        streak_penalty=0.0,
        beats=np.linspace(0.0, 1.5, 4),
        times_sec=np.linspace(0.0, 0.75, 4),
        beam_config=bio.LookaheadBeamConfig(biomech_weight=0.5),
    )
    assert out_bio_only.shape == (4,)
    # Non-fast path with history penalties and horizon=2 (exercises tau < end_t)
    out_hist = core.decode_logits_constrained_hold_mbr(
        logits,
        horizon=2,
        beam_width=2,
        repetition_penalty_base=1.1,
        hold_chain_penalty=0.5,
        crossover_penalty=0.5,
        doublestep_penalty=0.5,
        beats=np.linspace(0.0, 2.0, 5),
        times_sec=np.linspace(0.0, 1.0, 5),
        beam_config=cfg,
        motif_chart=ch_m,
    )
    assert out_hist.shape == (5,)
