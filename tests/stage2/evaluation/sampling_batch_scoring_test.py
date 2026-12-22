from __future__ import annotations

import unittest

import numpy as np

from stepcovnet.stage2 import datasets, hold_state
from stepcovnet.stage2.evaluation import (
    sampling,
    sampling_batch_scoring,
    sampling_batch_state,
)


class SamplingBatchScoringTest(unittest.TestCase):
    def test_public_all_exports_only(self) -> None:
        self.assertTrue(sampling_batch_scoring.__all__)
        self.assertTrue(
            all(not s.startswith("_") for s in sampling_batch_scoring.__all__)
        )
        for sym in sampling_batch_scoring.__all__:
            self.assertTrue(hasattr(sampling_batch_scoring, sym), sym)

    def test_jump_guards_and_positive_crossover_penalty_parity(self) -> None:
        rng = np.random.default_rng(77)
        b_cnt = 4
        n_steps = 8
        charts = [
            datasets.SelectionChart(
                song_key=f"s/{b}",
                difficulty="Hard",
                meter=8,
                bpm=140.0,
                density=4.0,
                times_sec=np.linspace(0.0, 2.0, n_steps, dtype=np.float64),
                beats=np.linspace(0.0, 4.0, n_steps, dtype=np.float64),
                arrow_codes=np.ones((n_steps,), dtype=np.int64),
                delta_beat_prev=np.full((n_steps,), 0.5, dtype=np.float32),
                delta_beat_next=np.full((n_steps,), 0.5, dtype=np.float32),
                beat_phase=np.zeros((n_steps,), dtype=np.float32),
                hold_states=np.zeros((n_steps, 4), dtype=np.float32),
                audio_path="",
                s1_hold_start_probs=np.full((n_steps,), 0.75, dtype=np.float32),
            )
            for b in range(b_cnt)
        ]
        raw_logits = rng.normal(scale=1.5, size=(b_cnt, 256)).astype(np.float32)
        holding = np.zeros((b_cnt, 4), dtype=np.float32)
        is_last = np.zeros((b_cnt,), dtype=bool)
        legal = np.ones((b_cnt, 256), dtype=bool)
        crossed = np.zeros((b_cnt, 256), dtype=np.float32)
        crossed[:, [1, 64]] = 1.0
        guards = ["none", "scale_non_jump", "gate_jump", "preserve_jump_odds"]
        fs = [hold_state.FootStanceState() for _ in range(b_cnt)]
        tracker = sampling_batch_state.BatchStepTracker(b_cnt)

        actual = sampling_batch_scoring.score_step_logits_batched(
            raw_logits,
            row_indices=np.arange(b_cnt),
            ref_charts=charts,
            t=2,
            rate_ctrls=[None] * b_cnt,
            generated_lists=[[] for _ in range(b_cnt)],
            holding_mat=holding,
            is_last_arr=is_last,
            foot_states=fs,
            legal_np=legal,
            crossed_full_np=crossed,
            hold_start_bias=np.full((b_cnt,), 0.2, dtype=np.float64),
            enforce_validity=True,
            repetition_penalty_base=np.ones((b_cnt,), dtype=np.float64),
            hold_chain_penalty=np.zeros((b_cnt,), dtype=np.float64),
            crossover_penalty=np.full((b_cnt,), 1.25, dtype=np.float64),
            doublestep_penalty=np.zeros((b_cnt,), dtype=np.float64),
            s1_hold_prior_alpha=np.ones((b_cnt,), dtype=np.float64),
            s1_hold_prior_center=np.full((b_cnt,), 0.25, dtype=np.float64),
            s1_hold_prior_jump_guard=guards,
            s1_hold_end_alpha=np.zeros((b_cnt,), dtype=np.float64),
            s1_hold_end_center=np.full((b_cnt,), 0.68, dtype=np.float64),
            tracker=tracker,
        )
        for b, guard in enumerate(guards):
            ref = sampling.score_step_logits(
                raw_logits[b],
                generated=[],
                holding=holding[b],
                is_last_step=False,
                hold_start_bias=0.2,
                enforce_validity=True,
                repetition_penalty_base=1.0,
                beats=charts[b].beats,
                t_idx=2,
                hold_chain_penalty=0.0,
                foot_state=fs[b],
                times_sec=charts[b].times_sec,
                crossover_penalty=1.25,
                doublestep_penalty=0.0,
                precomputed_legal_mask=legal[b],
                precomputed_crossed_mask=crossed[b],
                s1_hold_prior_bias=sampling.compute_s1_hold_prior_bias(
                    charts[b].s1_hold_start_probs, 2, alpha=1.0, center=0.25
                ),
                s1_hold_prior_jump_guard=guard,
            )
            np.testing.assert_allclose(actual[b], ref, atol=1e-6, rtol=1e-6)

    def test_crossed_none_with_crossover_deadband_and_row_offset(self) -> None:
        rng = np.random.default_rng(108)
        b_cnt = 4
        n_steps = 6
        charts = [
            datasets.SelectionChart(
                song_key=f"s/{b}",
                difficulty="Hard",
                meter=8,
                bpm=140.0,
                density=4.0,
                times_sec=np.linspace(0.0, 1.5, n_steps, dtype=np.float64),
                beats=np.linspace(0.0, 3.0, n_steps, dtype=np.float64),
                arrow_codes=np.ones((n_steps,), dtype=np.int64),
                delta_beat_prev=np.full((n_steps,), 0.5, dtype=np.float32),
                delta_beat_next=np.full((n_steps,), 0.5, dtype=np.float32),
                beat_phase=np.zeros((n_steps,), dtype=np.float32),
                hold_states=np.zeros((n_steps, 4), dtype=np.float32),
                audio_path="",
            )
            for b in range(b_cnt)
        ]
        raw_logits = rng.normal(scale=1.5, size=(b_cnt, 256)).astype(np.float32)
        # Boost single-tap raw probs on panel 3 (code 1) so crossover_deadband fires.
        raw_logits[:, [1, 4, 16, 64]] = 3.0
        holding = np.zeros((b_cnt, 4), dtype=np.float32)
        is_last = np.zeros((b_cnt,), dtype=bool)
        legal = np.ones((b_cnt, 256), dtype=bool)
        # Stance with L on panel 2 -> tapping panel 0/1 creates crossover or L on 3.
        fs = [
            hold_state.FootStanceState(
                last_foot="R",
                foot_l_panel=0,
                foot_r_panel=2,
                prev_panel=2,
                prev_single_beat=0.0,
                prev_single_time=0.0,
            )
            for _ in range(b_cnt)
        ]
        rc_ref = sampling.NoteKindRateController.for_difficulty(
            "Challenge", crossover_deadband=1.5, apply_note_kind=False
        )
        rc_vec = sampling.NoteKindRateController.for_difficulty(
            "Challenge", crossover_deadband=1.5, apply_note_kind=False
        )
        tracker = sampling_batch_state.BatchStepTracker(b_cnt)
        row_idx = np.array([2], dtype=np.int64)
        actual = sampling_batch_scoring.score_step_logits_batched(
            raw_logits,
            row_indices=row_idx,
            ref_charts=charts,
            t=1,
            rate_ctrls=[None, None, rc_vec, None],
            generated_lists=[[] for _ in range(b_cnt)],
            holding_mat=holding,
            is_last_arr=is_last,
            foot_states=fs,
            legal_np=legal,
            crossed_full_np=None,
            hold_start_bias=np.zeros((1,), dtype=np.float64),
            enforce_validity=True,
            repetition_penalty_base=np.ones((1,), dtype=np.float64),
            hold_chain_penalty=np.zeros((1,), dtype=np.float64),
            crossover_penalty=np.zeros((1,), dtype=np.float64),
            doublestep_penalty=np.zeros((1,), dtype=np.float64),
            s1_hold_prior_alpha=np.zeros((1,), dtype=np.float64),
            s1_hold_prior_center=np.full((1,), 0.25, dtype=np.float64),
            s1_hold_prior_jump_guard=["none"],
            s1_hold_end_alpha=np.zeros((1,), dtype=np.float64),
            s1_hold_end_center=np.full((1,), 0.68, dtype=np.float64),
            tracker=tracker,
        )
        rl_ref = rc_ref.apply(
            raw_logits[2],
            holding=holding[2],
            delta_beat_next=float(charts[2].delta_beat_next[1]),
            foot_state=fs[2],
            step_beat=float(charts[2].beats[1]),
            step_time_sec=float(charts[2].times_sec[1]),
            legal_mask=legal[2],
            precomputed_crossed_mask=None,
        )
        ref = sampling.score_step_logits(
            rl_ref,
            generated=[],
            holding=holding[2],
            is_last_step=False,
            hold_start_bias=0.0,
            enforce_validity=True,
            repetition_penalty_base=1.0,
            beats=charts[2].beats,
            t_idx=1,
            hold_chain_penalty=0.0,
            foot_state=fs[2],
            times_sec=charts[2].times_sec,
            crossover_penalty=0.0,
            doublestep_penalty=0.0,
            precomputed_legal_mask=legal[2],
        )
        np.testing.assert_allclose(actual[0], ref, atol=1e-6, rtol=1e-6)

    def test_scoring_remaining_branches(self) -> None:
        from stepcovnet.stage2.evaluation.sampling import fast_transitions

        # apply_rep_penalty_row_inplace: non-4gram fallback & base<=1.0 no-op
        lg = np.zeros(256, dtype=np.float32)
        sampling_batch_scoring.apply_rep_penalty_row_inplace(lg, [1, 2, 3, 4], base=1.0)
        sampling_batch_scoring.apply_rep_penalty_row_inplace(
            lg, [1, 2, 1, 2, 1], base=1.2, min_ngram=2
        )
        # Empty active rows early return
        ch = datasets.SelectionChart(
            song_key="s/empty",
            difficulty="Hard",
            meter=8,
            bpm=140.0,
            density=4.0,
            times_sec=np.linspace(0.0, 2.0, 8, dtype=np.float64),
            beats=np.linspace(0.0, 4.0, 8, dtype=np.float64),
            arrow_codes=np.ones((8,), dtype=np.int64),
            delta_beat_prev=np.full((8,), 0.5, dtype=np.float32),
            delta_beat_next=np.full((8,), 0.5, dtype=np.float32),
            beat_phase=np.zeros((8,), dtype=np.float32),
            hold_states=np.zeros((8, 4), dtype=np.float32),
            audio_path="",
            s1_hold_start_probs=np.full((8,), 0.01, dtype=np.float32),
        )
        tracker = sampling_batch_state.BatchStepTracker(1)
        empty_out = sampling_batch_scoring.score_step_logits_batched(
            lg[None, :],
            row_indices=np.zeros(0, dtype=np.int64),
            ref_charts=[ch],
            t=0,
            rate_ctrls=[None],
            generated_lists=[[]],
            holding_mat=np.zeros((1, 4), dtype=np.float32),
            is_last_arr=np.zeros((1,), dtype=bool),
            foot_states=[hold_state.FootStanceState()],
            legal_np=np.ones((1, 256), dtype=bool),
            crossed_full_np=None,
            hold_start_bias=np.zeros(0),
            enforce_validity=False,
            repetition_penalty_base=np.zeros(0),
            hold_chain_penalty=np.zeros(0),
            crossover_penalty=np.zeros(0),
            doublestep_penalty=np.zeros(0),
            s1_hold_prior_alpha=np.zeros(0),
            s1_hold_prior_center=np.zeros(0),
            s1_hold_prior_jump_guard=[],
            s1_hold_end_alpha=np.zeros(0),
            s1_hold_end_center=np.zeros(0),
            tracker=tracker,
        )
        self.assertEqual(empty_out.shape, (0, 256))

        # Rate controller: hold_rc_gate suppresses, overheld panel, min_raw_* suppression, negative hold/jump deltas
        rc = sampling.NoteKindRateController(
            hold_min=0.2,
            hold_max=0.3,
            jump_min=0.2,
            jump_max=0.3,
            prior_steps=0.0,
            min_raw_hold_prob=0.99,
            min_raw_jump_prob=0.99,
            s1_hold_rc_gate=0.5,
            max_taps_while_held=1,
            crossover_deadband=0.5,
        )
        rc.steps = 100
        rc.n_holds = 0
        rc.n_jumps = 0
        rc.taps_while_held[0] = 2
        holding_h = np.array([[1.0, 0.0, 0.0, 0.0]], dtype=np.float32)
        fs_h = [
            hold_state.FootStanceState(
                held_owner=((0, "L"),), prev_panel=1, last_foot="L"
            )
        ]
        raw_l = np.zeros((1, 256), dtype=np.float32)
        raw_l[0, [1, 4, 16, 64]] = 2.0
        crossed = np.zeros((1, 256), dtype=np.float32)
        crossed[0, [1, 4]] = 1.0
        tracker_h = sampling_batch_state.BatchStepTracker(1)
        tracker_h.hold_bits[0] = 1
        tracker_h.streak_panel[0] = 0
        tracker_h.streak_len[0] = 6
        with fast_transitions.fast_transition_guard_scope(
            fast_jack_penalty=0.5, fast_jump_overlap_penalty=0.5, max_dt_sec=0.5
        ):
            out = sampling_batch_scoring.score_step_logits_batched(
                raw_l,
                row_indices=np.array([0], dtype=np.int64),
                ref_charts=[ch],
                t=2,
                rate_ctrls=[rc],
                generated_lists=[[64]],
                holding_mat=holding_h,
                is_last_arr=np.array([False]),
                foot_states=fs_h,
                legal_np=np.ones((1, 256), dtype=bool),
                crossed_full_np=crossed,
                hold_start_bias=np.zeros(1),
                enforce_validity=True,
                repetition_penalty_base=np.ones(1),
                hold_chain_penalty=np.array([1.0]),
                crossover_penalty=np.array([-1.0]),
                doublestep_penalty=np.array([1.0]),
                s1_hold_prior_alpha=np.array([1.0]),
                s1_hold_prior_center=np.array([0.2]),
                s1_hold_prior_jump_guard=["none"],
                s1_hold_end_alpha=np.zeros(1),
                s1_hold_end_center=np.array([0.5]),
                tracker=tracker_h,
                streak_penalty=0.5,
                hold_dur_release_bias=np.array(
                    [[0.5, 0.0, 0.0, 0.0]], dtype=np.float32
                ),
                s1_jump_prior_alpha=np.zeros(1),
                s1_jump_prior_center=np.array([0.5]),
            )
        self.assertEqual(out.shape, (1, 256))
        # High holds/jumps trigger negative hold/jump deltas
        rc_hi = sampling.NoteKindRateController(
            hold_min=0.0, hold_max=0.01, jump_min=0.0, jump_max=0.01, prior_steps=0.0
        )
        rc_hi.steps = 100
        rc_hi.n_holds = 50
        rc_hi.n_jumps = 50
        out_hi = sampling_batch_scoring.score_step_logits_batched(
            raw_l,
            row_indices=np.array([0], dtype=np.int64),
            ref_charts=[ch],
            t=2,
            rate_ctrls=[rc_hi],
            generated_lists=[[64]],
            holding_mat=np.zeros((1, 4), dtype=np.float32),
            is_last_arr=np.array([False]),
            foot_states=[hold_state.FootStanceState()],
            legal_np=np.ones((1, 256), dtype=bool),
            crossed_full_np=None,
            hold_start_bias=np.zeros(1),
            enforce_validity=False,
            repetition_penalty_base=np.ones(1),
            hold_chain_penalty=np.zeros(1),
            crossover_penalty=np.zeros(1),
            doublestep_penalty=np.zeros(1),
            s1_hold_prior_alpha=np.zeros(1),
            s1_hold_prior_center=np.array([0.5]),
            s1_hold_prior_jump_guard=["none"],
            s1_hold_end_alpha=np.zeros(1),
            s1_hold_end_center=np.array([0.5]),
            tracker=sampling_batch_state.BatchStepTracker(1),
        )
        self.assertEqual(out_hi.shape, (1, 256))
        # Edge branches: out-of-range rep token (87->86), rc.apply_note_kind=False (152),
        # crossover_deadband denom<=0 (204->148), all-masked raw_p in rate controller (219, 223),
        # guarded rows with ok=False (285), delta==0/jump>hold_start/p_hold==0 (289->283, 292->283, 305->283),
        # enforce_validity=False with crossover_penalty<0 (375), s1_hold_end legal/none (427->433),
        # s1_jump_prior_alpha>0 with center=None (449->399), hold_dur_release_bias unheld/tiny (479->478, 483->480),
        # hold_chain_penalty with t>=len(beats) (491->513), neg crossover ok=False (561),
        # crossed_full_np=None with xp==0 (576->574), ds_masks with dp==0 (589->587)
        lg_rep = np.zeros(256, dtype=np.float32)
        sampling_batch_scoring.apply_rep_penalty_row_inplace(
            lg_rep, [999, 999, 999, 999, 999], base=1.2
        )
        ch_j = datasets.SelectionChart(
            song_key="s/jump",
            difficulty="Hard",
            meter=8,
            bpm=140.0,
            density=4.0,
            times_sec=np.linspace(0.0, 2.0, 8, dtype=np.float64),
            beats=np.linspace(0.0, 4.0, 8, dtype=np.float64),
            arrow_codes=np.ones((8,), dtype=np.int64),
            delta_beat_prev=np.full((8,), 0.5, dtype=np.float32),
            delta_beat_next=np.full((8,), 0.5, dtype=np.float32),
            beat_phase=np.zeros((8,), dtype=np.float32),
            hold_states=np.zeros((8, 4), dtype=np.float32),
            audio_path="",
            s1_hold_start_probs=np.full((8,), 0.9, dtype=np.float32),
            s1_hold_end_probs=np.full((8,), 0.9, dtype=np.float32),
        )
        ch_j.s1_jump_probs = np.full((8,), 0.5, dtype=np.float32)
        rc_zero = sampling.NoteKindRateController(
            hold_min=0.2,
            hold_max=0.3,
            jump_min=0.2,
            jump_max=0.3,
            prior_steps=0.0,
            crossover_deadband=0.5,
            crossover_min=0.1,
        )
        rc_zero.steps = 10
        rc_zero.n_single_steps = 0
        rc_zero.n_holds = 0
        rc_zero.n_jumps = 0
        rc_ok_r = sampling.NoteKindRateController(
            hold_min=0.2,
            hold_max=0.3,
            jump_min=0.2,
            jump_max=0.3,
            prior_steps=0.0,
            min_raw_hold_prob=0.0,
            min_raw_jump_prob=0.0,
        )
        rc_ok_r.steps = 10
        rc_ok_r.n_holds = 0
        rc_ok_r.n_jumps = 0
        rc_c_hi = sampling.NoteKindRateController(
            hold_min=0.0,
            hold_max=1.0,
            jump_min=0.0,
            jump_max=1.0,
            apply_note_kind=False,
            crossover_deadband=0.5,
            crossover_min=0.05,
            prior_steps=0.0,
        )
        rc_c_hi.n_single_steps = 10
        rc_c_hi.n_crossovers = 9
        rc_none_c = sampling.NoteKindRateController(
            hold_min=0.0,
            hold_max=1.0,
            jump_min=0.0,
            jump_max=1.0,
            apply_note_kind=False,
        )
        all_neg = np.full((4, 256), -1e9, dtype=np.float32)
        jump_dom = np.full((4, 256), -1e9, dtype=np.float32)
        jump_dom[0, 65] = 5.0  # jump only -> eff_delta=0, p_jump>p_hold_start
        jump_dom[1, 65] = 5.0  # gate_jump
        jump_dom[2, 128] = 5.0  # preserve_jump_odds tiny delta via log1p underflow
        jump_dom[2, 0] = 20.0
        jump_dom[3, 128] = 5.0
        tr4 = sampling_batch_state.BatchStepTracker(4)
        tr4.hold_bits[0] = 1
        sampling_batch_scoring.score_step_logits_batched(
            all_neg,
            row_indices=np.arange(4, dtype=np.int64),
            ref_charts=[ch_j] * 4,
            t=2,
            rate_ctrls=[rc_zero, rc_ok_r, rc_c_hi, rc_none_c],
            generated_lists=[[64]] * 4,
            holding_mat=np.zeros((4, 4), dtype=np.float32),
            is_last_arr=np.zeros(4, dtype=bool),
            foot_states=[hold_state.FootStanceState()] * 4,
            legal_np=np.zeros((4, 256), dtype=bool),
            crossed_full_np=None,
            hold_start_bias=np.zeros(4),
            enforce_validity=False,
            repetition_penalty_base=np.ones(4),
            hold_chain_penalty=np.full(4, 1.0),
            crossover_penalty=np.array([-1.0, 0.0, 0.0, 0.0]),
            doublestep_penalty=np.zeros(4),
            s1_hold_prior_alpha=np.array([1.0, 1.0, 1.0, 0.0]),
            s1_hold_prior_center=np.full(4, 0.2),
            s1_hold_prior_jump_guard=[
                "scale_non_jump",
                "gate_jump",
                "preserve_jump_odds",
                "none",
            ],
            s1_hold_end_alpha=np.array([1.0, 0.0, 0.0, 0.0]),
            s1_hold_end_center=np.full(4, 0.1),
            tracker=tr4,
            hold_dur_release_bias=np.full((4, 4), 1e-9, dtype=np.float32),
            s1_jump_prior_alpha=np.array([1.0, 0.0, 0.0, 0.0]),
            s1_jump_prior_center=None,
        )
        # jump_dom with scale_non_jump (eff_delta=0), gate_jump (p_jump>p_hold), preserve_jump_odds (jump_shift==0)
        # plus hold_chain_penalty with t=99 >= len(beats), hold_bits=1 with dp=0 and xover<0
        tr_jd = sampling_batch_state.BatchStepTracker(3)
        tr_jd.hold_bits[0] = 1
        fs_jd = [
            hold_state.FootStanceState(
                held_owner=((0, "L"),), prev_panel=1, last_foot="L"
            ),
            hold_state.FootStanceState(),
            hold_state.FootStanceState(),
        ]
        sampling_batch_scoring.score_step_logits_batched(
            jump_dom[:3],
            row_indices=np.arange(3, dtype=np.int64),
            ref_charts=[ch_j] * 3,
            t=2,
            rate_ctrls=[None, None, None],
            generated_lists=[[64]] * 3,
            holding_mat=np.array(
                [[1.0, 0.0, 0.0, 0.0], [0.0, 0.0, 0.0, 0.0], [0.0, 0.0, 0.0, 0.0]],
                dtype=np.float32,
            ),
            is_last_arr=np.zeros(3, dtype=bool),
            foot_states=fs_jd,
            legal_np=np.ones((3, 256), dtype=bool),
            crossed_full_np=np.ones((3, 256), dtype=np.float32),
            hold_start_bias=np.zeros(3),
            enforce_validity=True,
            repetition_penalty_base=np.ones(3),
            hold_chain_penalty=np.zeros(3),
            crossover_penalty=np.array([-1.0, 0.0, 0.0]),
            doublestep_penalty=np.zeros(3),
            s1_hold_prior_alpha=np.array([1.0, 1.0, 1e-320]),
            s1_hold_prior_center=np.full(3, 0.2),
            s1_hold_prior_jump_guard=[
                "scale_non_jump",
                "gate_jump",
                "preserve_jump_odds",
            ],
            s1_hold_end_alpha=np.zeros(3),
            s1_hold_end_center=np.full(3, 0.5),
            tracker=tr_jd,
            hold_dur_release_bias=np.full((3, 4), 1e-9, dtype=np.float32),
        )
        # hold_chain_penalty with t >= len(beats) (491->513) & neg crossover with ok_p False (561)
        lg_x = np.full((1, 256), -1e9, dtype=np.float32)
        lg_x[0, 64] = -1e8
        cr_x = np.zeros((1, 256), dtype=np.float32)
        cr_x[0, 64] = 1.0
        sampling_batch_scoring.score_step_logits_batched(
            lg_x,
            row_indices=np.array([0], dtype=np.int64),
            ref_charts=[ch_j],
            t=10,
            rate_ctrls=[None],
            generated_lists=[[64]],
            holding_mat=np.zeros((1, 4), dtype=np.float32),
            is_last_arr=np.zeros(1, dtype=bool),
            foot_states=[hold_state.FootStanceState()],
            legal_np=np.ones((1, 256), dtype=bool),
            crossed_full_np=cr_x,
            hold_start_bias=np.zeros(1),
            enforce_validity=True,
            repetition_penalty_base=np.ones(1),
            hold_chain_penalty=np.array([1.0]),
            crossover_penalty=np.array([-1.0]),
            doublestep_penalty=np.zeros(1),
            s1_hold_prior_alpha=np.zeros(1),
            s1_hold_prior_center=np.array([0.5]),
            s1_hold_prior_jump_guard=["none"],
            s1_hold_end_alpha=np.zeros(1),
            s1_hold_end_center=np.array([0.5]),
            tracker=sampling_batch_state.BatchStepTracker(1),
        )
        # Real ok_p=False via +inf logits (285, 561) with zero private mocks
        lg_inf = np.full((1, 256), -1e9, dtype=np.float32)
        lg_inf[0, 64] = np.inf
        with np.errstate(invalid="ignore"):
            sampling_batch_scoring.score_step_logits_batched(
                lg_inf,
                row_indices=np.array([0], dtype=np.int64),
                ref_charts=[ch_j],
                t=2,
                rate_ctrls=[rc_ok_r],
                generated_lists=[[64]],
                holding_mat=np.zeros((1, 4), dtype=np.float32),
                is_last_arr=np.zeros(1, dtype=bool),
                foot_states=[hold_state.FootStanceState()],
                legal_np=np.ones((1, 256), dtype=bool),
                crossed_full_np=cr_x,
                hold_start_bias=np.zeros(1),
                enforce_validity=True,
                repetition_penalty_base=np.ones(1),
                hold_chain_penalty=np.zeros(1),
                crossover_penalty=np.array([-1.0]),
                doublestep_penalty=np.zeros(1),
                s1_hold_prior_alpha=np.array([1.0]),
                s1_hold_prior_center=np.array([0.2]),
                s1_hold_prior_jump_guard=["scale_non_jump"],
                s1_hold_end_alpha=np.zeros(1),
                s1_hold_end_center=np.array([0.5]),
                tracker=sampling_batch_state.BatchStepTracker(1),
            )
        # Close final sampling_batch_scoring branches: 152, 223, 413->415, 427->433, 449->399, 589->587
        ch_eq = datasets.SelectionChart(
            song_key="s/eq",
            difficulty="Hard",
            meter=8,
            bpm=140.0,
            density=4.0,
            times_sec=np.linspace(0.0, 2.0, 8, dtype=np.float64),
            beats=np.linspace(0.0, 4.0, 8, dtype=np.float64),
            arrow_codes=np.ones((8,), dtype=np.int64),
            delta_beat_prev=np.full((8,), 0.5, dtype=np.float32),
            delta_beat_next=np.full((8,), 0.5, dtype=np.float32),
            beat_phase=np.zeros((8,), dtype=np.float32),
            hold_states=np.zeros((8, 4), dtype=np.float32),
            audio_path="",
            s1_hold_start_probs=np.full((8,), 0.5, dtype=np.float32),
            s1_hold_end_probs=np.full((8,), 0.5, dtype=np.float32),
        )
        ch_eq.s1_jump_probs = np.full((8,), 0.5, dtype=np.float32)
        rc_minh = sampling.NoteKindRateController(
            hold_min=0.2,
            hold_max=0.3,
            jump_min=0.0,
            jump_max=1.0,
            prior_steps=0.0,
            min_raw_hold_prob=0.99,
        )
        rc_minh.steps = 10
        rc_minh.n_holds = 0
        tr_eq = sampling_batch_state.BatchStepTracker(2)
        tr_eq.hold_bits[0] = 1
        fs_eq = [
            hold_state.FootStanceState(
                held_owner=((0, "L"),),
                prev_panel=1,
                last_foot="R",
                foot_l_panel=0,
                foot_r_panel=1,
            ),
            hold_state.FootStanceState(),
        ]
        sampling_batch_scoring.score_step_logits_batched(
            np.zeros((2, 256), dtype=np.float32),
            row_indices=np.arange(2, dtype=np.int64),
            ref_charts=[ch_eq, ch_eq],
            t=2,
            rate_ctrls=[None, rc_minh],
            generated_lists=[[64], [64]],
            holding_mat=np.array(
                [[1.0, 0.0, 0.0, 0.0], [0.0, 0.0, 0.0, 0.0]], dtype=np.float32
            ),
            is_last_arr=np.zeros(2, dtype=bool),
            foot_states=fs_eq,
            legal_np=np.ones((2, 256), dtype=bool),
            crossed_full_np=np.zeros((2, 256), dtype=np.float32),
            hold_start_bias=np.zeros(2),
            enforce_validity=True,
            repetition_penalty_base=np.ones(2),
            hold_chain_penalty=np.zeros(2),
            crossover_penalty=np.array([-1.0, 0.0]),
            doublestep_penalty=np.zeros(2),
            s1_hold_prior_alpha=np.array([1.0, 0.0]),
            s1_hold_prior_center=np.full(2, 0.5),
            s1_hold_prior_jump_guard=["scale_non_jump", "none"],
            s1_hold_end_alpha=np.array([1.0, 0.0]),
            s1_hold_end_center=np.full(2, 0.5),
            tracker=tr_eq,
            s1_jump_prior_alpha=np.array([1.0, 0.0]),
            s1_jump_prior_center=np.full(2, 0.5),
        )
        self.assertEqual(out_hi.shape, (1, 256))

    def test_vectorized_s2a_logodds_and_pool_parity_and_edge_branches(self) -> None:
        rng = np.random.default_rng(17)
        p_a = np.array([0.55, 0.20, 0.18, 0.07], dtype=np.float64)
        p_b = np.array([0.30, 0.40, 0.25, 0.05], dtype=np.float64)
        post_ok_a = np.tile(
            np.concatenate([np.log(p_a), [0.3]]).astype(np.float32), (4, 1)
        )
        post_ok_b = np.tile(
            np.concatenate([np.log(p_b), [-0.2]]).astype(np.float32), (4, 1)
        )
        post_nan = post_ok_a.copy()
        post_nan[1, 2] = np.nan
        post_short = post_ok_a[:1]  # t=1 out of bounds

        def _mk_chart(
            post: np.ndarray | None, diff: str = "Challenge"
        ) -> datasets.SelectionChart:
            ch = datasets.SelectionChart(
                song_key="s/p",
                difficulty=diff,
                meter=10,
                bpm=120.0,
                density=4.0,
                times_sec=np.linspace(0.0, 1.0, 4, dtype=np.float64),
                beats=np.linspace(0.0, 2.0, 4, dtype=np.float64),
                arrow_codes=np.ones((4,), dtype=np.int64),
                delta_beat_prev=np.full((4,), 0.5, dtype=np.float32),
                delta_beat_next=np.full((4,), 0.5, dtype=np.float32),
                beat_phase=np.zeros((4,), dtype=np.float32),
                hold_states=np.zeros((4, 4), dtype=np.float32),
                audio_path="",
            )
            ch.stage2a_posteriors = post
            return ch

        # Rows:
        # 0: linear + logodds (active)
        # 1: geo + logodds (active)
        # 2: weight=0, beta=0 (inactive skip)
        # 3: missing posterior (None)
        # 4: out-of-bounds posterior (t=1 >= len=1)
        # 5: NaN posterior
        # 6: legal mask restricts to single active kind (< 2 active kinds)
        charts = [
            _mk_chart(post_ok_a),
            _mk_chart(post_ok_b),
            _mk_chart(post_ok_a),
            _mk_chart(None),
            _mk_chart(post_short),
            _mk_chart(post_nan),
            _mk_chart(post_ok_a),
        ]
        n = len(charts)
        raw = rng.normal(scale=1.2, size=(n, 256)).astype(np.float32)
        holding = np.zeros((n, 4), dtype=np.float32)
        legal = np.stack(
            [
                hold_state.valid_action_mask(holding[i], is_last_step=False)
                for i in range(n)
            ],
            axis=0,
        )
        legal[6] = False
        legal[6, 1] = True  # single tap class only (< 2 active kinds)
        betas = np.array([0.25, 0.35, 0.0, 0.2, 0.2, 0.2, 0.0], dtype=np.float64)
        weights = np.array([0.5, 0.6, 0.0, 0.5, 0.5, 0.5, 0.5], dtype=np.float64)
        modes = ["linear", "geo", "linear", "geo", "linear", "geo", "linear"]

        for enforce_val in (True, False):
            # Reference per-row scalar scoring via s1_priors
            ref = np.empty_like(raw)
            for i in range(n):
                ref[i] = sampling.score_step_logits(
                    raw[i],
                    generated=[],
                    holding=holding[i],
                    is_last_step=False,
                    hold_start_bias=0.0,
                    enforce_validity=enforce_val,
                    repetition_penalty_base=1.0,
                    beats=charts[i].beats,
                    times_sec=charts[i].times_sec,
                    t_idx=1,
                    s2a_logodds_kind_deltas=sampling.compute_s2a_logodds_kind_deltas(
                        charts[i].stage2a_posteriors,
                        1,
                        beta=float(betas[i]),
                        difficulty=charts[i].difficulty,
                    ),
                    s2a_posteriors=charts[i].stage2a_posteriors,
                    s2a_kind_pool_weight=float(weights[i]),
                    s2a_kind_pool_mode=modes[i],
                    precomputed_legal_mask=legal[i],
                )

            batched = sampling_batch_scoring.score_step_logits_batched(
                raw,
                row_indices=np.arange(n, dtype=np.int64),
                ref_charts=charts,
                t=1,
                rate_ctrls=[None] * n,
                generated_lists=[[] for _ in range(n)],
                holding_mat=holding,
                is_last_arr=np.zeros(n, dtype=bool),
                foot_states=[hold_state.FootStanceState() for _ in range(n)],
                legal_np=legal,
                crossed_full_np=None,
                hold_start_bias=np.zeros(n),
                enforce_validity=enforce_val,
                repetition_penalty_base=np.ones(n),
                hold_chain_penalty=np.zeros(n),
                crossover_penalty=np.zeros(n),
                doublestep_penalty=np.zeros(n),
                s1_hold_prior_alpha=np.zeros(n),
                s1_hold_prior_center=np.full(n, 0.25),
                s1_hold_prior_jump_guard=["none"] * n,
                s1_hold_end_alpha=np.zeros(n),
                s1_hold_end_center=np.full(n, 0.68),
                s2a_logodds_beta=betas,
                s2a_kind_pool_weight=weights,
                s2a_kind_pool_mode=modes,
                tracker=sampling_batch_state.BatchStepTracker(n),
            )
            np.testing.assert_allclose(batched, ref, rtol=0.0, atol=1e-6)

        # Early-exit branches: all missing/out-of-bounds, all NaN, all <2 active kinds,
        # and default pool_modes=None
        for edge_charts in (
            [_mk_chart(None)],
            [_mk_chart(post_nan)],
        ):
            out_e = sampling_batch_scoring.score_step_logits_batched(
                raw[:1],
                row_indices=np.array([0], dtype=np.int64),
                ref_charts=edge_charts,
                t=1,
                rate_ctrls=[None],
                generated_lists=[[]],
                holding_mat=holding[:1],
                is_last_arr=np.zeros(1, dtype=bool),
                foot_states=[hold_state.FootStanceState()],
                legal_np=legal[:1],
                crossed_full_np=None,
                hold_start_bias=np.zeros(1),
                enforce_validity=True,
                repetition_penalty_base=np.ones(1),
                hold_chain_penalty=np.zeros(1),
                crossover_penalty=np.zeros(1),
                doublestep_penalty=np.zeros(1),
                s1_hold_prior_alpha=np.zeros(1),
                s1_hold_prior_center=np.full(1, 0.25),
                s1_hold_prior_jump_guard=["none"],
                s1_hold_end_alpha=np.zeros(1),
                s1_hold_end_center=np.full(1, 0.68),
                s2a_logodds_beta=np.array([0.2]),
                s2a_kind_pool_weight=np.array([0.5]),
                s2a_kind_pool_mode=None,
                tracker=sampling_batch_state.BatchStepTracker(1),
            )
            np.testing.assert_allclose(
                out_e[0], np.where(legal[0], raw[0], -1e9), atol=1e-6
            )

        out_1k = sampling_batch_scoring.score_step_logits_batched(
            raw[6:7],
            row_indices=np.array([0], dtype=np.int64),
            ref_charts=[charts[6]],
            t=1,
            rate_ctrls=[None],
            generated_lists=[[]],
            holding_mat=holding[6:7],
            is_last_arr=np.zeros(1, dtype=bool),
            foot_states=[hold_state.FootStanceState()],
            legal_np=legal[6:7],
            crossed_full_np=None,
            hold_start_bias=np.zeros(1),
            enforce_validity=True,
            repetition_penalty_base=np.ones(1),
            hold_chain_penalty=np.zeros(1),
            crossover_penalty=np.zeros(1),
            doublestep_penalty=np.zeros(1),
            s1_hold_prior_alpha=np.zeros(1),
            s1_hold_prior_center=np.full(1, 0.25),
            s1_hold_prior_jump_guard=["none"],
            s1_hold_end_alpha=np.zeros(1),
            s1_hold_end_center=np.full(1, 0.68),
            s2a_kind_pool_weight=np.array([0.5]),
            s2a_kind_pool_mode=["linear"],
            tracker=sampling_batch_state.BatchStepTracker(1),
        )
        np.testing.assert_allclose(
            out_1k[0], np.where(legal[6], raw[6], -1e9), atol=1e-6
        )

        # Single-mode batches (only geo, only linear) ensure both sel branches tested
        for mode_s in ("geo", "linear"):
            out_sm = sampling_batch_scoring.score_step_logits_batched(
                raw[:1],
                row_indices=np.array([0], dtype=np.int64),
                ref_charts=[charts[0]],
                t=1,
                rate_ctrls=[None],
                generated_lists=[[]],
                holding_mat=holding[:1],
                is_last_arr=np.zeros(1, dtype=bool),
                foot_states=[hold_state.FootStanceState()],
                legal_np=legal[:1],
                crossed_full_np=None,
                hold_start_bias=np.zeros(1),
                enforce_validity=True,
                repetition_penalty_base=np.ones(1),
                hold_chain_penalty=np.zeros(1),
                crossover_penalty=np.zeros(1),
                doublestep_penalty=np.zeros(1),
                s1_hold_prior_alpha=np.zeros(1),
                s1_hold_prior_center=np.full(1, 0.25),
                s1_hold_prior_jump_guard=["none"],
                s1_hold_end_alpha=np.zeros(1),
                s1_hold_end_center=np.full(1, 0.68),
                s2a_kind_pool_weight=np.array([0.5]),
                s2a_kind_pool_mode=[mode_s],
                tracker=sampling_batch_state.BatchStepTracker(1),
            )
            ref_sm = sampling.score_step_logits(
                raw[0],
                generated=[],
                holding=holding[0],
                is_last_step=False,
                hold_start_bias=0.0,
                enforce_validity=True,
                repetition_penalty_base=1.0,
                s2a_posteriors=charts[0].stage2a_posteriors,
                t_idx=1,
                s2a_kind_pool_weight=0.5,
                s2a_kind_pool_mode=mode_s,
                precomputed_legal_mask=legal[0],
            )
            np.testing.assert_allclose(out_sm[0], ref_sm, rtol=0.0, atol=1e-6)


if __name__ == "__main__":
    unittest.main()
