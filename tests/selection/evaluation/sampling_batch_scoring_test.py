from __future__ import annotations

import unittest

import numpy as np

from stepcovnet.selection import datasets, hold_state
from stepcovnet.selection.evaluation import (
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


if __name__ == "__main__":
    unittest.main()
