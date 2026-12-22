from __future__ import annotations

import numpy as np
import pytest

from stepcovnet.generator import joint_rerank
from stepcovnet.stage1 import constants as stage1_constants
from stepcovnet.stage2 import hold_state, playability


def _code(digits: tuple[int, int, int, int]) -> int:
    return digits[0] * 64 + digits[1] * 16 + digits[2] * 4 + digits[3]


_TAP_L = _code((1, 0, 0, 0))
_TAP_D = _code((0, 1, 0, 0))
_TAP_U = _code((0, 0, 1, 0))
_HOLD_START_L = _code((2, 0, 0, 0))
_HOLD_END_L = _code((3, 0, 0, 0))


def _fixed_code_output(
    codes: list[int],
    *,
    logprob: float = -0.2,
    entropy: float = 0.5,
    n_illegal_holds: int = 0,
) -> joint_rerank.CandidateStage2Output:
    n = len(codes)
    return joint_rerank.CandidateStage2Output(
        arrow_codes=np.array(codes, dtype=np.int64),
        step_logprobs=np.full((n,), logprob, dtype=np.float64),
        step_entropies=np.full((n,), entropy, dtype=np.float64),
        n_illegal_holds=n_illegal_holds,
    )


def test_identify_ambiguous_slots_respects_gates_and_shape() -> None:
    probs = np.full((2, stage1_constants.N_SLOTS), 0.05, dtype=np.float64)
    probs[0, 0] = 0.30
    probs[0, 1] = 0.70
    probs[0, 6] = 0.45
    probs[0, 12] = 0.45
    probs[0, 24] = np.nan
    probs[1, 0] = 0.55
    probs[1, 12] = 0.60
    probs[1, 24] = 0.40

    slot_db = np.zeros_like(probs)
    slot_db[1, 0] = -24.0
    quiet_mask = np.zeros_like(probs, dtype=bool)
    quiet_mask[1, 12] = True

    idx = joint_rerank.identify_ambiguous_slots(
        probs, quiet_mask=quiet_mask, slot_db=slot_db
    )
    assert idx.tolist() == [12, 48 + 24]

    idx_with_32nd = joint_rerank.identify_ambiguous_slots(
        probs,
        config=joint_rerank.RerankConfig(exclude_32nd=False),
        quiet_mask=quiet_mask,
        slot_db=slot_db,
    )
    assert idx_with_32nd.tolist() == [6, 12, 48 + 24]

    with pytest.raises(ValueError, match="48 slots"):
        joint_rerank.identify_ambiguous_slots(np.zeros((2, 16)))
    with pytest.raises(ValueError, match="1D or 2D"):
        joint_rerank.identify_ambiguous_slots(np.zeros((1, 2, 48)))
    with pytest.raises(ValueError, match="quiet_mask"):
        joint_rerank.identify_ambiguous_slots(probs, quiet_mask=np.zeros((4,)))


def test_build_active_windows_skips_confident_and_generates_k4_k8() -> None:
    probs = np.full((16, 48), 0.05, dtype=np.float64)
    probs[0, 0] = 0.49
    probs[0, 12] = 0.53
    probs[1, 0] = 0.42
    probs[2, 0] = 0.31
    probs[8, 0] = 0.95

    active_k4, total_w = joint_rerank.build_active_windows(
        probs, config=joint_rerank.RerankConfig(max_candidates=4)
    )
    assert total_w == 2
    assert len(active_k4) == 1
    assert active_k4[0].window_index == 0
    assert active_k4[0].ambiguous_slots == (0, 12, 48)
    assert len(active_k4[0].candidates) == 4
    c0 = active_k4[0].candidates[0]
    assert (c0[0], c0[12], c0[48]) == (False, True, False)

    active_k8, _ = joint_rerank.build_active_windows(
        probs, config=joint_rerank.RerankConfig(max_candidates=8)
    )
    assert len(active_k8) == 1
    assert len(active_k8[0].candidates) == 8
    assert len({c.tobytes() for c in active_k8[0].candidates}) == 8
    assert all(not c[96] for c in active_k8[0].candidates)

    active_k1, total_k1 = joint_rerank.build_active_windows(
        probs, config=joint_rerank.RerankConfig(max_candidates=1)
    )
    assert active_k1 == []
    assert total_k1 == 2


def test_bernoulli_loglik_and_surrogate_blending() -> None:
    p = np.array([0.8, 0.2, 0.6], dtype=np.float64)
    m = np.array([True, False, True], dtype=bool)
    expected = float(np.log(0.8) + np.log(0.8) + np.log(0.6))
    assert joint_rerank.compute_s1_bernoulli_loglik(p, m) == pytest.approx(expected)

    idx, weights = joint_rerank.select_top_m_surrogate_members(
        [0.10, 0.20, 0.20, 0.05], top_m=2
    )
    assert idx.tolist() == [1, 2]
    assert weights.tolist() == pytest.approx([0.5, 0.5])

    lp_a = np.log(np.array([[0.8, 0.2] + [0.0] * 254], dtype=np.float64) + 1e-12)
    lp_b = np.log(np.array([[0.2, 0.8] + [0.0] * 254], dtype=np.float64) + 1e-12)
    blended = joint_rerank.blend_surrogate_logprobs([lp_a, lp_b], [0.5, 0.5])
    assert np.exp(blended[0, 0]) == pytest.approx(0.5, abs=1e-6)
    assert np.exp(blended[0, 1]) == pytest.approx(0.5, abs=1e-6)

    with pytest.raises(ValueError):
        joint_rerank.select_top_m_surrogate_members([0.0, 0.0], top_m=1)
    with pytest.raises(ValueError):
        joint_rerank.blend_surrogate_logprobs([], [])
    with pytest.raises(ValueError):
        joint_rerank.blend_surrogate_logprobs([lp_a, lp_b[:, :4]], [0.5, 0.5])


def test_decode_legal_window_logprobs_enforces_holds_and_temp() -> None:
    empty = joint_rerank.decode_legal_window_logprobs(
        np.zeros((0, 256), dtype=np.float64)
    )
    assert empty.arrow_codes.shape == (0,)
    assert empty.n_illegal_holds == 0

    logits = np.full((2, 256), -10.0, dtype=np.float64)
    logits[:, _TAP_L] = 50.0  # illegal while L held
    logits[:, _TAP_D] = 5.0
    logits[1, _HOLD_END_L] = 6.0

    out_t1 = joint_rerank.decode_legal_window_logprobs(
        logits, init_hold_bits=1, temperature=1.0
    )
    out_t2 = joint_rerank.decode_legal_window_logprobs(
        logits, init_hold_bits=1, temperature=2.0
    )
    assert out_t1.n_illegal_holds == 0
    valid_lut = hold_state.valid_action_mask_table()
    assert bool(valid_lut[1, 0, 0, int(out_t1.arrow_codes[0])])
    assert int(out_t1.arrow_codes[0]) == _TAP_D
    assert int(out_t1.arrow_codes[1]) == _HOLD_END_L
    assert float(np.mean(out_t2.step_entropies)) > float(np.mean(out_t1.step_entropies))

    with pytest.raises(ValueError):
        joint_rerank.decode_legal_window_logprobs(logits, temperature=0.0)
    with pytest.raises(ValueError):
        joint_rerank.decode_legal_window_logprobs(np.zeros((2, 10)))


def test_score_candidate_joint_and_mergesort_tie_break() -> None:
    cfg = joint_rerank.RerankConfig(
        lambda_s2=0.5, lambda_ent=0.2, lambda_play=1.0, play_penalty_unit=0.25
    )
    jack_out = _fixed_code_output([_TAP_L, _TAP_L], logprob=-0.4, entropy=0.6)
    alt_out = _fixed_code_output([_TAP_L, _TAP_D], logprob=-0.4, entropy=0.6)
    beats = np.array([0.0, 0.25], dtype=np.float64)
    times = np.array([0.0, 0.12], dtype=np.float64)
    bd_jack, _, _ = joint_rerank.score_candidate_joint(
        0,
        -1.0,
        jack_out,
        init_state=playability.BioMechState(),
        init_hold_bits=0,
        beats=beats,
        times=times,
        config=cfg,
    )
    bd_alt, _, _ = joint_rerank.score_candidate_joint(
        1,
        -1.0,
        alt_out,
        init_state=playability.BioMechState(),
        init_hold_bits=0,
        beats=beats,
        times=times,
        config=cfg,
    )
    assert bd_jack.n_fast_jacks == 1
    assert bd_alt.n_fast_jacks == 0
    assert bd_alt.total_score - bd_jack.total_score == pytest.approx(0.25)

    # Invalid code outside 0..255 is flagged illegal.
    _, _, _, _, n_ill = joint_rerank.evaluate_window_playability(
        np.array([999], dtype=np.int64),
        init_state=playability.BioMechState(),
        init_hold_bits=0,
    )
    assert n_ill == 1

    tie_a = joint_rerank.CandidateScoreBreakdown(2, 1.0, 0.0, 0.0, 0.0, 0.0, 1, 0, 0, 0)
    tie_b = joint_rerank.CandidateScoreBreakdown(0, 1.0, 0.0, 0.0, 0.0, 0.0, 1, 0, 0, 0)
    tie_c = joint_rerank.CandidateScoreBreakdown(1, 2.0, 0.0, 0.0, 0.0, 0.0, 1, 0, 0, 0)
    order = joint_rerank.rank_candidate_scores([tie_a, tie_b, tie_c])
    assert order.tolist() == [2, 1, 0]


def test_rerank_stage1_onsets_passthrough_flips_history_and_legality() -> None:
    probs = np.full((16, 48), 0.05, dtype=np.float64)
    probs[0, 0] = 0.90
    probs[0, 12] = 0.48
    probs[8, 0] = 0.49
    times = np.arange(16 * 48, dtype=np.float64) * 0.01

    calls: list[tuple[int, np.ndarray]] = []

    def _scorer_prefer_add(
        window_step_slots: list[np.ndarray],
        window_beats: list[np.ndarray],
        window_times: list[np.ndarray] | None,
        history_codes: np.ndarray,
        history_beats: np.ndarray,
        history_times: np.ndarray | None,
        init_hold_bits: int,
    ) -> list[joint_rerank.CandidateStage2Output]:
        del window_beats, window_times, history_beats, history_times
        calls.append((init_hold_bits, history_codes.copy()))
        outs: list[joint_rerank.CandidateStage2Output] = []
        for idx, slots in enumerate(window_step_slots):
            if len(calls) == 1 and idx == 1:
                codes = [_HOLD_START_L if i == 0 else _TAP_D for i in range(len(slots))]
                outs.append(_fixed_code_output(codes, logprob=-0.01, entropy=0.05))
            elif len(calls) == 2 and idx == 1:
                outs.append(
                    _fixed_code_output([_TAP_L] * len(slots), logprob=0.0, entropy=0.0)
                )
            else:
                outs.append(
                    _fixed_code_output([_TAP_U] * len(slots), logprob=-0.5, entropy=1.0)
                )
        return outs

    res_off = joint_rerank.rerank_stage1_onsets(
        probs, _scorer_prefer_add, config=joint_rerank.RerankConfig(max_candidates=1)
    )
    assert calls == []
    assert np.array_equal(res_off.selected_mask, res_off.base_mask)
    assert res_off.active_windows == 0

    cfg = joint_rerank.RerankConfig(
        max_candidates=4, lambda_s2=2.0, lambda_ent=1.0, lambda_play=1.0
    )
    res = joint_rerank.rerank_stage1_onsets(
        probs, _scorer_prefer_add, config=cfg, times=times
    )
    assert res.selected_mask.shape == probs.shape
    assert res.active_windows == 2
    assert bool(res.selected_mask[0, 0]) is True
    assert bool(res.selected_mask[0, 12]) is True
    assert bool(res.selected_mask[8, 0]) is False
    assert res.n_illegal_holds == 0
    assert calls[1][0] == 1
    assert _HOLD_START_L in calls[1][1].tolist()

    def _all_illegal(
        window_step_slots: list[np.ndarray],
        *_args: object,
    ) -> list[joint_rerank.CandidateStage2Output]:
        return [
            _fixed_code_output([_HOLD_END_L] * len(s), logprob=0.0, entropy=0.0)
            for s in window_step_slots
        ]

    with pytest.raises(ValueError, match="violated hold legality"):
        joint_rerank.rerank_stage1_onsets(probs, _all_illegal, config=cfg)

    with pytest.raises(ValueError, match="returned"):
        joint_rerank.rerank_stage1_onsets(probs, lambda *_args: [], config=cfg)


def test_rerank_stage1_onsets_advances_state_across_inactive_gaps() -> None:
    # 3 windows of 8 beats (bars 0..8, 8..16, 16..24):
    # - Window 0 (0..384): unambiguous hold start L at bar 0 (leading gap before win 1)
    # - Window 1 (384..768): active ambiguous slot at bar 8 -> emits hold start D (bits=1|2=3)
    # - Window 2 (768..1152): skipped inactive window with confident hold-end D + hold-start U (bits=1|4=5)
    # - Window 3 (1152..1536): active ambiguous slot at bar 24
    probs = np.full((32, 48), 0.05, dtype=np.float64)
    probs[0, 0] = 0.95  # leading confident onset (win 0)
    probs[8, 0] = 0.52  # active win 1 (O_0 has onset -> hold start D)
    probs[16, 0] = 0.95  # inactive gap (win 2) release D
    probs[17, 0] = 0.95  # inactive gap (win 2) hold start U (bits=4)
    probs[24, 0] = 0.48  # active win 3
    times = np.arange(32 * 48, dtype=np.float64) * 0.01

    _HOLD_START_D = _code((0, 2, 0, 0))
    _HOLD_END_D = _code((0, 3, 0, 0))
    _HOLD_START_U = _code((0, 0, 2, 0))

    seen: list[tuple[int, int, list[int]]] = []

    def _scorer_gap(
        window_step_slots: list[np.ndarray],
        window_beats: list[np.ndarray],
        window_times: list[np.ndarray] | None,
        history_codes: np.ndarray,
        history_beats: np.ndarray,
        history_times: np.ndarray | None,
        init_hold_bits: int,
    ) -> list[joint_rerank.CandidateStage2Output]:
        del window_beats, window_times, history_beats, history_times
        seen.append((len(window_step_slots), init_hold_bits, history_codes.tolist()))
        call_idx = len(seen)
        if call_idx == 1:
            # Leading gap (win 0): starts L hold (bit 0 -> hold_bits=1).
            return [_fixed_code_output([_HOLD_START_L])]
        if call_idx == 2:
            # Active win 1: O_0 (k=0, len=1) starts D (hold_bits=1|2=3).
            return [
                _fixed_code_output(
                    [_HOLD_START_D] * len(s),
                    logprob=-0.01 if k == 0 else -1.0,
                )
                for k, s in enumerate(window_step_slots)
            ]
        if call_idx == 3:
            # Skipped inactive win 2: release D then start U (hold_bits=4).
            return [_fixed_code_output([_HOLD_END_D, _HOLD_START_U])]
        # Active win 3: must observe hold_bits=4 (NOT stale 2 or 0) and full history.
        return [
            _fixed_code_output([_TAP_L] * len(s), logprob=-0.1)
            for s in window_step_slots
        ]

    cfg = joint_rerank.RerankConfig(max_candidates=2, lambda_s2=1.0)
    res = joint_rerank.rerank_stage1_onsets(probs, _scorer_gap, config=cfg, times=times)
    assert res.active_windows == 2
    assert res.total_windows == 4
    assert res.n_illegal_holds == 0
    assert seen[0] == (1, 0, [])
    assert seen[1] == (2, 1, [_HOLD_START_L])
    assert seen[2] == (1, 3, [_HOLD_START_L, _HOLD_START_D])
    # hold_bits after win 0 (1) -> win 1 (starts D => 1|2=3) -> win 2 (ends D => 1, starts U => 1|4=5)
    assert seen[3] == (2, 5, [_HOLD_START_L, _HOLD_START_D, _HOLD_END_D, _HOLD_START_U])

    # Illegal hold transition inside a skipped inactive gap raises when enforce_legal=True.
    def _bad_gap_scorer(
        window_step_slots: list[np.ndarray], *_args: object
    ) -> list[joint_rerank.CandidateStage2Output]:
        return [_fixed_code_output([_HOLD_END_L] * len(s)) for s in window_step_slots]

    with pytest.raises(ValueError, match="gap trajectory violated hold legality"):
        joint_rerank.rerank_stage1_onsets(probs, _bad_gap_scorer, config=cfg)

    with pytest.raises(ValueError, match="1 gap trajectory"):
        joint_rerank.rerank_stage1_onsets(probs, lambda *_args: [], config=cfg)


def test_joint_rerank_edge_branches_and_validation() -> None:
    # Empty probs in build_active_windows.
    wins, total = joint_rerank.build_active_windows(np.zeros((0,), dtype=np.float64))
    assert wins == [] and total == 0

    # Validation errors on select_top_m_surrogate_members / blend_surrogate_logprobs.
    with pytest.raises(ValueError, match="top_m"):
        joint_rerank.select_top_m_surrogate_members([1.0], top_m=0)
    with pytest.raises(ValueError, match="non-empty"):
        joint_rerank.select_top_m_surrogate_members([])
    with pytest.raises(ValueError, match="weights"):
        joint_rerank.blend_surrogate_logprobs([np.zeros((1, 256))], [1.0, 2.0])

    # Empty breakdown list.
    assert joint_rerank.rank_candidate_scores([]).size == 0

    # max_candidates=8 with 2 ambiguous slots: one below all_add_threshold (0.35),
    # one above all_drop_threshold (0.65) -> exercises lines 147->149, 149->146, 153->158.
    p_ext = np.full((8, 48), 0.05, dtype=np.float64)
    p_ext[0, 0] = 0.32
    p_ext[1, 0] = 0.68
    ext_wins, _ = joint_rerank.build_active_windows(
        p_ext, config=joint_rerank.RerankConfig(max_candidates=8)
    )
    assert len(ext_wins) == 1

    # Active window preceded by empty gap (all < threshold) skips gap scorer call
    # AND legal fallback picks legal[0] when top-scoring candidate is illegal (622).
    p_mix = np.full((16, 48), 0.05, dtype=np.float64)
    p_mix[8, 0] = 0.90
    p_mix[8, 12] = 0.55

    def _top_illegal_second_legal(
        window_step_slots: list[np.ndarray], *_args: object
    ) -> list[joint_rerank.CandidateStage2Output]:
        return [
            _fixed_code_output([_HOLD_END_L] * len(s), logprob=0.0, entropy=0.0)
            if idx == 0
            else _fixed_code_output([_TAP_L] * len(s), logprob=-100.0, entropy=0.5)
            for idx, s in enumerate(window_step_slots)
        ]

    res = joint_rerank.rerank_stage1_onsets(
        p_mix,
        _top_illegal_second_legal,
        config=joint_rerank.RerankConfig(max_candidates=2, lambda_s2=1.0),
    )
    assert res.n_illegal_holds == 0
    assert res.window_results[0].chosen_index == 1
