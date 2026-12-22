from __future__ import annotations

import os
import sys
import time
import unittest

import numpy as np
import torch

from stepcovnet.core import metrics
from stepcovnet.stage2 import config, constants, datasets, hold_state, models
from stepcovnet.stage2.evaluation import (
    ensemble_generate,
    ensemble_step,
    sampling,
    sampling_batch,
)


def _make_wave20d_charts(
    b_cnt: int,
    n_steps: int,
    *,
    seed: int = 123,
) -> list[datasets.SelectionChart]:
    rng = np.random.default_rng(seed)
    diffs = ["Beginner", "Easy", "Medium", "Hard", "Challenge"]
    charts: list[datasets.SelectionChart] = []
    for b in range(b_cnt):
        raw_hp = rng.uniform(0.0, 0.7, size=(n_steps,)).astype(np.float32)
        raw_sp = rng.uniform(0.5, 1.0, size=(n_steps,)).astype(np.float32)
        cal_hp = sampling.calibrate_s1_hold_start_probs(raw_hp, raw_sp, slot_gate=0.82)
        he_probs = rng.uniform(0.0, 0.9, size=(n_steps,)).astype(np.float32)
        dt_b = rng.choice(np.array([0.25, 0.5, 1.0], dtype=np.float32), size=(n_steps,))
        beats = np.cumsum(dt_b.astype(np.float64))
        times = beats * 0.42
        ch = datasets.SelectionChart(
            song_key=f"pack/wave20d_{b}",
            difficulty=diffs[b % len(diffs)],
            meter=8 + (b % 5),
            bpm=142.0,
            density=4.0,
            times_sec=times,
            beats=beats,
            arrow_codes=np.ones((n_steps,), dtype=np.int64),
            delta_beat_prev=dt_b,
            delta_beat_next=dt_b,
            beat_phase=np.mod(beats, 1.0).astype(np.float32),
            hold_states=np.zeros((n_steps, 4), dtype=np.float32),
            audio_path="",
            s1_hold_start_probs=cal_hp,
            s1_hold_end_probs=he_probs,
        )
        ch.s1_slot_probs = raw_sp
        charts.append(ch)
    return charts


class SamplingBatchParityTest(unittest.TestCase):
    def test_public_all_exports_only(self) -> None:
        self.assertTrue(sampling_batch.__all__)
        self.assertTrue(all(not s.startswith("_") for s in sampling_batch.__all__))
        for sym in sampling_batch.__all__:
            self.assertTrue(hasattr(sampling_batch, sym), sym)

    def test_valid_mask_and_recency_batched_match_scalar(self) -> None:
        rng = np.random.default_rng(7)
        b_cnt = 20
        holding = np.zeros((b_cnt, constants.N_PANELS), dtype=np.float32)
        for b in range(16):
            for p in range(constants.N_PANELS):
                holding[b, p] = float((b >> p) & 1)
        active = np.ones((b_cnt,), dtype=bool)
        active[17:] = False
        is_last = np.array([bool(b % 2) for b in range(b_cnt)], dtype=bool)

        actual_masks = np.zeros((b_cnt, constants.N_ARROW_CLASSES), dtype=bool)
        sampling_batch.fill_valid_action_masks_batched(
            actual_masks, holding, active_mask=active, is_last_arr=is_last
        )
        for b in range(b_cnt):
            if active[b]:
                exp_m = hold_state.valid_action_mask(
                    holding[b], is_last_step=bool(is_last[b])
                )
                np.testing.assert_array_equal(actual_masks[b], exp_m)
            else:
                self.assertTrue(bool(np.all(actual_masks[b])))

        last_active = rng.uniform(0.0, 20.0, size=(b_cnt, constants.N_PANELS))
        has_active = rng.uniform(size=(b_cnt, constants.N_PANELS)) > 0.3
        cur_beats = rng.uniform(20.0, 40.0, size=(b_cnt,))
        actual_rec = sampling_batch.panel_recency_features_batched(
            last_active, has_active, cur_beats
        )
        for b in range(b_cnt):
            exp_rec = hold_state.panel_recency_features(
                last_active[b], has_active[b], float(cur_beats[b])
            )
            np.testing.assert_allclose(actual_rec[b], exp_rec, atol=1e-7, rtol=1e-7)

    def test_fast_rep_penalty_matches_reference(self) -> None:
        rng = np.random.default_rng(31)
        small_vocab = [0, 1, 4, 16, 64, 17, 128]
        for trial in range(150):
            n_hist = int(rng.integers(0, 32))
            history = [
                int(small_vocab[i])
                for i in rng.integers(0, len(small_vocab), size=n_hist)
            ]
            logits = rng.normal(loc=-1.0, scale=2.5, size=(256,)).astype(np.float32)
            base = 1.04 if trial % 2 == 0 else 1.10
            expected = sampling.apply_itgpt_repetition_penalty(
                logits, history, base=base
            )
            actual = logits.copy()
            sampling_batch.apply_rep_penalty_row_inplace(actual, history, base=base)
            np.testing.assert_array_equal(actual, expected)

    def test_sample_from_logits_batched_matches_scalar_bit_exact(self) -> None:
        rng_data = np.random.default_rng(55)
        b_cnt = 24
        logits = rng_data.normal(scale=2.0, size=(b_cnt, 256)).astype(np.float32)
        # Inject invalid logits and edge-case all-invalid row
        logits[:, ::3] = -1e9
        logits[5, :] = -1e9
        # Row with ties
        logits[7, [1, 4, 16, 64]] = 2.5

        greedy_arr = np.array([b % 7 == 0 for b in range(b_cnt)], dtype=bool)
        temp_arr = np.array(
            [1.0 if b % 5 == 0 else (0.0 if b == 11 else 0.97) for b in range(b_cnt)],
            dtype=np.float64,
        )
        top_p_arr = np.array(
            [1.0 if b % 4 == 0 else 0.95 for b in range(b_cnt)], dtype=np.float64
        )
        kp_arr = np.array([b % 3 != 0 for b in range(b_cnt)], dtype=bool)
        nk_temp_arr = np.array(
            [1.0 if b % 6 == 0 else 0.30 for b in range(b_cnt)], dtype=np.float64
        )

        rngs_ref = [np.random.default_rng(1000 + b) for b in range(b_cnt)]
        rngs_vec = [np.random.default_rng(1000 + b) for b in range(b_cnt)]

        expected = np.array(
            [
                sampling.sample_from_logits(
                    logits[b],
                    rngs_ref[b],
                    greedy=bool(greedy_arr[b]),
                    temperature=float(temp_arr[b]),
                    top_p=float(top_p_arr[b]),
                    kind_preserving_top_p=bool(kp_arr[b]),
                    note_kind_temperature=float(nk_temp_arr[b]),
                )
                for b in range(b_cnt)
            ],
            dtype=np.int64,
        )
        actual = sampling_batch.sample_from_logits_batched(
            logits,
            rngs_vec,
            greedy=greedy_arr,
            temperature=temp_arr,
            top_p=top_p_arr,
            kind_preserving_top_p=kp_arr,
            note_kind_temperature=nk_temp_arr,
        )
        np.testing.assert_array_equal(actual, expected)
        # Ensure RNG stream states also advanced identically.
        for b in range(b_cnt):
            self.assertEqual(rngs_vec[b].random(), rngs_ref[b].random())

    def test_wave20d_full_flags_scored_logits_and_sequence_parity(self) -> None:
        b_cnt = 12
        n_steps = 32
        charts = _make_wave20d_charts(b_cnt, n_steps, seed=901)
        rng_logits = np.random.default_rng(2026)

        row_decoding: list[dict[str, object]] = []
        for ch in charts:
            a_i, c_i = sampling.resolve_s1_hold_prior_params(
                ch.difficulty, alpha=1.0, center=0.25, per_difficulty=True
            )
            row_decoding.append(
                {
                    "s1_hold_prior_alpha": a_i,
                    "s1_hold_prior_center": c_i,
                    "s1_hold_prior_jump_guard": (
                        "preserve_jump_odds" if ch.difficulty == "Hard" else "none"
                    ),
                }
            )

        with sampling.rate_control_bands_scope("cp0_hihold2"):
            rc_ref = [
                sampling.NoteKindRateController.for_difficulty(
                    ch.difficulty,
                    crossover_deadband=0.5 if idx % 4 == 0 else 0.0,
                    apply_note_kind=True,
                    s1_hold_start_probs=ch.s1_hold_start_probs,
                    s1_hold_rate_control=0.25,
                    s1_hold_rc_gate=0.10,
                )
                for idx, ch in enumerate(charts)
            ]
            rc_vec = [
                sampling.NoteKindRateController.for_difficulty(
                    ch.difficulty,
                    crossover_deadband=0.5 if idx % 4 == 0 else 0.0,
                    apply_note_kind=True,
                    s1_hold_start_probs=ch.s1_hold_start_probs,
                    s1_hold_rate_control=0.25,
                    s1_hold_rc_gate=0.10,
                )
                for idx, ch in enumerate(charts)
            ]

        class _MinimalPrep:
            def __init__(self) -> None:
                self.real_b_cnt = b_cnt
                self.b_cnt = b_cnt
                self.max_n = n_steps
                self.ref_charts = charts
                self.generated_codes_pad = np.full((b_cnt, n_steps), -1, dtype=np.int64)
                self.consec_du_pad = np.zeros((b_cnt, n_steps + 1), dtype=np.int64)

        prep_vec = _MinimalPrep()
        rngs_ref = [np.random.default_rng(700 + b) for b in range(b_cnt)]
        rngs_vec = [np.random.default_rng(700 + b) for b in range(b_cnt)]
        gen_ref: list[list[int]] = [[] for _ in range(b_cnt)]
        gen_vec: list[list[int]] = [[] for _ in range(b_cnt)]
        hold_ref = np.zeros((b_cnt, 4), dtype=np.float32)
        hold_vec = np.zeros((b_cnt, 4), dtype=np.float32)
        la_ref = np.zeros((b_cnt, 4), dtype=np.float64)
        la_vec = np.zeros((b_cnt, 4), dtype=np.float64)
        ha_ref = np.zeros((b_cnt, 4), dtype=bool)
        ha_vec = np.zeros((b_cnt, 4), dtype=bool)
        fs_ref = [hold_state.FootStanceState() for _ in range(b_cnt)]
        fs_vec = [hold_state.FootStanceState() for _ in range(b_cnt)]
        prev_vec = np.full((b_cnt, 1), constants.START_TOKEN_ID, dtype=np.int64)
        du_vec = [[0] for _ in range(b_cnt)]
        legal_np = np.ones((b_cnt, 256), dtype=bool)
        crossed_np = np.zeros((b_cnt, 256), dtype=np.float32)
        active_mask = np.ones((b_cnt,), dtype=bool)
        tracker = sampling_batch.BatchStepTracker(b_cnt)

        for t in range(n_steps):
            raw_logits = rng_logits.normal(scale=2.2, size=(b_cnt, 256)).astype(
                np.float32
            )
            is_last_arr = np.full((b_cnt,), t == n_steps - 1, dtype=bool)
            sampling_batch.fill_valid_action_masks_batched(
                legal_np, hold_vec, active_mask=active_mask, is_last_arr=is_last_arr
            )
            for b in range(b_cnt):
                for p in range(256):
                    if constants.IS_SINGLE_TAP_CLASS[p]:
                        nxt = hold_state.update_foot_stance_state(
                            fs_ref[b],
                            p,
                            float(charts[b].beats[t]),
                            float(charts[b].times_sec[t]),
                        )
                        crossed_np[b, p] = (
                            1.0 if hold_state.is_crossed_stance(nxt) else 0.0
                        )
                    else:
                        crossed_np[b, p] = 0.0

            # Compute scalar reference scored logits & codes
            ref_scored = np.empty((b_cnt, 256), dtype=np.float32)
            ref_codes = np.empty((b_cnt,), dtype=np.int64)
            for b in range(b_cnt):
                ch = charts[b]
                rd = row_decoding[b]
                rl = rc_ref[b].apply(
                    raw_logits[b],
                    holding=hold_ref[b],
                    delta_beat_next=float(ch.delta_beat_next[t]),
                    foot_state=fs_ref[b],
                    step_beat=float(ch.beats[t]),
                    step_time_sec=float(ch.times_sec[t]),
                    legal_mask=legal_np[b],
                    precomputed_crossed_mask=(
                        crossed_np[b] if rc_ref[b].crossover_deadband > 0.0 else None
                    ),
                    s1_hold_prob=sampling.get_s1_hold_prob_at_step(
                        ch.s1_hold_start_probs, t
                    ),
                )
                s_logits = sampling.score_step_logits(
                    rl,
                    generated=gen_ref[b],
                    holding=hold_ref[b],
                    is_last_step=bool(is_last_arr[b]),
                    hold_start_bias=0.0,
                    enforce_validity=True,
                    repetition_penalty_base=1.04,
                    beats=ch.beats,
                    t_idx=t,
                    hold_chain_penalty=3.0,
                    foot_state=fs_ref[b],
                    times_sec=ch.times_sec,
                    crossover_penalty=-1.75,
                    doublestep_penalty=1.5,
                    precomputed_legal_mask=legal_np[b],
                    precomputed_crossed_mask=crossed_np[b],
                    s1_hold_prior_bias=sampling.compute_s1_hold_prior_bias(
                        ch.s1_hold_start_probs,
                        t,
                        alpha=float(rd["s1_hold_prior_alpha"]),
                        center=float(rd["s1_hold_prior_center"]),
                    ),
                    s1_hold_prior_jump_guard=str(rd["s1_hold_prior_jump_guard"]),
                    s1_hold_end_bias=sampling.compute_s1_hold_end_bias(
                        ch.s1_hold_end_probs,
                        t,
                        holding=hold_ref[b],
                        alpha=0.5,
                        center=0.68,
                    ),
                )
                ref_scored[b] = s_logits
                c_ref = sampling.sample_from_logits(
                    s_logits,
                    rngs_ref[b],
                    greedy=False,
                    temperature=0.97,
                    top_p=0.95,
                    kind_preserving_top_p=True,
                    note_kind_temperature=0.30,
                )
                ref_codes[b] = c_ref

            vec_scored = sampling_batch.score_step_logits_batched(
                raw_logits,
                row_indices=np.arange(b_cnt),
                ref_charts=charts,
                t=t,
                rate_ctrls=rc_vec,
                generated_lists=gen_vec,
                holding_mat=hold_vec,
                is_last_arr=is_last_arr,
                foot_states=fs_vec,
                legal_np=legal_np,
                crossed_full_np=crossed_np,
                hold_start_bias=np.zeros((b_cnt,), dtype=np.float64),
                enforce_validity=True,
                repetition_penalty_base=np.full((b_cnt,), 1.04, dtype=np.float64),
                hold_chain_penalty=np.full((b_cnt,), 3.0, dtype=np.float64),
                crossover_penalty=np.full((b_cnt,), -1.75, dtype=np.float64),
                doublestep_penalty=np.full((b_cnt,), 1.5, dtype=np.float64),
                s1_hold_prior_alpha=np.array(
                    [float(rd["s1_hold_prior_alpha"]) for rd in row_decoding],
                    dtype=np.float64,
                ),
                s1_hold_prior_center=np.array(
                    [float(rd["s1_hold_prior_center"]) for rd in row_decoding],
                    dtype=np.float64,
                ),
                s1_hold_prior_jump_guard=[
                    str(rd["s1_hold_prior_jump_guard"]) for rd in row_decoding
                ],
                s1_hold_end_alpha=np.full((b_cnt,), 0.5, dtype=np.float64),
                s1_hold_end_center=np.full((b_cnt,), 0.68, dtype=np.float64),
                tracker=tracker,
            )
            np.testing.assert_allclose(vec_scored, ref_scored, atol=1e-6, rtol=1e-6)

            sampling_batch.sample_step_and_advance_state_batched(
                prep_vec,
                t,
                ens_logits_np=raw_logits,
                active_mask=active_mask,
                is_last_arr=is_last_arr,
                rngs=rngs_vec,
                rate_ctrls=rc_vec,
                generated_lists=gen_vec,
                prev_tok_np=prev_vec,
                consec_du_hists=du_vec,
                holding_mat=hold_vec,
                last_active_mat=la_vec,
                has_active_mat=ha_vec,
                foot_states=fs_vec,
                legal_np=legal_np,
                crossed_full_np=crossed_np,
                greedy=False,
                temperature=0.97,
                top_p=0.95,
                kind_preserving_top_p=True,
                hold_start_bias=0.0,
                enforce_validity=True,
                repetition_penalty_base=1.04,
                hold_chain_penalty=3.0,
                crossover_penalty=-1.75,
                doublestep_penalty=1.5,
                s1_hold_prior_alpha=1.0,
                s1_hold_prior_center=0.25,
                s1_hold_prior_jump_guard="none",
                s1_hold_end_alpha=0.5,
                s1_hold_end_center=0.68,
                note_kind_temperature=0.30,
                row_decoding=row_decoding,
                tracker=tracker,
            )

            # Advance reference state
            for b in range(b_cnt):
                c_ref = int(ref_codes[b])
                gen_ref[b].append(c_ref)
                hold_ref[b] = hold_state.update_hold_state(hold_ref[b], c_ref)
                la_ref[b], ha_ref[b] = hold_state.update_panel_recency_state(
                    la_ref[b], ha_ref[b], c_ref, float(charts[b].beats[t])
                )
                fs_ref[b] = hold_state.update_foot_stance_state(
                    fs_ref[b],
                    c_ref,
                    float(charts[b].beats[t]),
                    float(charts[b].times_sec[t]),
                )
                rc_ref[b].update(
                    c_ref, is_crossover=hold_state.is_crossed_stance(fs_ref[b])
                )
                self.assertEqual(gen_vec[b][-1], c_ref)

        for b in range(b_cnt):
            arr = np.asarray(gen_vec[b], dtype=np.int64)
            violations, _, _ = metrics.compute_chart_validity_violations(arr)
            self.assertEqual(violations, 0)

    def test_e2e_batched_matches_single_chart_with_wave20d_flags(self) -> None:
        exp = config.SelectionExperimentConfig(
            dataset=config.SelectionDatasetConfig(
                training_index_path="idx.json",
                audio_feature_type=constants.AUDIO_TYPE_NONE,
                context_len=8,
                use_hold_state_input=True,
                use_foot_stance_input=True,
            ),
            model=config.SelectionModelConfig(
                model_type=constants.MODEL_TYPE_DDC,
                lstm_units=16,
                lstm_layers=1,
            ),
            run=config.SelectionRunConfig(),
        )
        torch.manual_seed(17)
        mdl = models.build_selection_model(exp).eval()
        charts = _make_wave20d_charts(4, 24, seed=404)
        row_decoding = []
        for ch in charts:
            a_i, c_i = sampling.resolve_s1_hold_prior_params(
                ch.difficulty, alpha=1.0, center=0.25, per_difficulty=True
            )
            row_decoding.append(
                {"s1_hold_prior_alpha": a_i, "s1_hold_prior_center": c_i}
            )
        seeds = [101, 102, 103, 104]
        dev = torch.device("cpu")
        with sampling.rate_control_bands_scope("cp0_hihold2"):
            batched = ensemble_generate.generate_charts_ensemble_autoregressive_batched(
                [(mdl, exp)],
                [[ch] for ch in charts],
                [1.0],
                device=dev,
                greedy=False,
                temperature=0.97,
                top_p=0.95,
                kind_preserving_top_p=True,
                repetition_penalty_base=1.04,
                crossover_penalty=-1.75,
                doublestep_penalty=1.5,
                note_kind_rate_control=True,
                note_kind_temperature=0.30,
                seeds=seeds,
                per_chart_decoding=row_decoding,
                compile_step=False,
            )
            for idx, ch in enumerate(charts):
                rd = row_decoding[idx]
                serial = ensemble_generate.generate_chart_ensemble_autoregressive(
                    [(mdl, exp)],
                    [ch],
                    [1.0],
                    device=dev,
                    greedy=False,
                    temperature=0.97,
                    top_p=0.95,
                    kind_preserving_top_p=True,
                    repetition_penalty_base=1.04,
                    crossover_penalty=-1.75,
                    doublestep_penalty=1.5,
                    s1_hold_prior_alpha=float(rd["s1_hold_prior_alpha"]),
                    s1_hold_prior_center=float(rd["s1_hold_prior_center"]),
                    note_kind_rate_control=True,
                    note_kind_temperature=0.30,
                    seed=seeds[idx],
                    compile_step=False,
                )
                np.testing.assert_array_equal(batched[idx], serial)

    def test_batched_step_speedup_over_scalar_loop(self) -> None:
        b_cnt, n_steps = 30, 80
        charts = _make_wave20d_charts(b_cnt, n_steps, seed=808)

        class _Prep:
            def __init__(self) -> None:
                self.real_b_cnt = b_cnt
                self.b_cnt = b_cnt
                self.max_n = n_steps
                self.ref_charts = charts
                self.generated_codes_pad = np.full((b_cnt, n_steps), -1, dtype=np.int64)
                self.consec_du_pad = np.zeros((b_cnt, n_steps + 1), dtype=np.int64)

        prep = _Prep()
        rng = np.random.default_rng(1)
        raw_logits = rng.normal(scale=2.0, size=(b_cnt, 256)).astype(np.float32)
        active_mask = np.ones((b_cnt,), dtype=bool)
        is_last = np.zeros((b_cnt,), dtype=bool)
        rngs = [np.random.default_rng(50 + b) for b in range(b_cnt)]
        with sampling.rate_control_bands_scope("cp0_hihold2"):
            rcs = [
                sampling.NoteKindRateController.for_difficulty(
                    ch.difficulty, apply_note_kind=True
                )
                for ch in charts
            ]
        gens: list[list[int]] = [[] for _ in range(b_cnt)]
        prev_tok = np.full((b_cnt, 1), constants.START_TOKEN_ID, dtype=np.int64)
        du_h = [[0] for _ in range(b_cnt)]
        holding = np.zeros((b_cnt, 4), dtype=np.float32)
        la = np.zeros((b_cnt, 4), dtype=np.float64)
        ha = np.zeros((b_cnt, 4), dtype=bool)
        fs = [hold_state.FootStanceState() for _ in range(b_cnt)]
        legal = np.ones((b_cnt, 256), dtype=bool)
        crossed = np.zeros((b_cnt, 256), dtype=np.float32)

        t0 = time.perf_counter()
        for t in range(n_steps):
            ensemble_step.sample_step_and_advance_state(
                prep,
                t,
                ens_logits_np=raw_logits,
                active_mask=active_mask,
                is_last_arr=is_last,
                rngs=rngs,
                rate_ctrls=rcs,
                generated_lists=gens,
                prev_tok_np=prev_tok,
                consec_du_hists=du_h,
                holding_mat=holding,
                last_active_mat=la,
                has_active_mat=ha,
                foot_states=fs,
                legal_np=legal,
                crossed_full_np=crossed,
                greedy=False,
                temperature=0.97,
                top_p=0.95,
                kind_preserving_top_p=True,
                hold_start_bias=0.0,
                enforce_validity=True,
                repetition_penalty_base=1.04,
                hold_chain_penalty=3.0,
                crossover_penalty=-1.75,
                doublestep_penalty=1.5,
                note_kind_temperature=0.30,
            )
        dt_ms = (time.perf_counter() - t0) * 1000.0 / n_steps
        # Shared CI runners under pytest-cov instrumentation run ~3-4x slower.
        under_cov = (
            sys.gettrace() is not None
            or os.environ.get("CI", "").lower() == "true"
            or (
                hasattr(sys, "monitoring")
                and sys.monitoring.get_tool(sys.monitoring.COVERAGE_ID) is not None
            )
        )
        limit_ms = 12.0 if under_cov else 3.0
        self.assertLess(
            dt_ms, limit_ms, f"expected <{limit_ms:.1f} ms/step, got {dt_ms:.3f}"
        )

    def test_sample_batch_edge_branches(self) -> None:
        # Empty logits (43)
        empty_out = sampling_batch.sample_from_logits_batched(
            np.zeros((0, 256), dtype=np.float32),
            [],
            greedy=np.zeros(0, dtype=bool),
            temperature=np.zeros(0),
            top_p=np.zeros(0),
            kind_preserving_top_p=np.zeros(0, dtype=bool),
            note_kind_temperature=np.zeros(0),
        )
        self.assertEqual(empty_out.shape, (0,))
        # All-invalid stochastic row (92)
        all_inv = np.full((1, 256), -1e9, dtype=np.float32)
        self.assertEqual(
            sampling_batch.sample_from_logits_batched(
                all_inv,
                [np.random.default_rng(0)],
                greedy=np.array([False]),
                temperature=np.array([1.0]),
                top_p=np.array([0.9]),
                kind_preserving_top_p=np.array([True]),
                note_kind_temperature=np.array([0.5]),
            ).shape,
            (1,),
        )
        # kp_sub=True with kind_total=0 (130->183), sub_ok=False (148), tp_k>=1.0 (157->172),
        # and factored note_kind_temp fallback (197->192, 200->202)
        from unittest import mock

        lg = np.full((1, 256), -1e9, dtype=np.float32)
        lg[0, 64] = 5.0
        with mock.patch.object(
            sampling_batch.sampling,
            "NOTE_KIND_MASK_MAT",
            np.zeros_like(sampling_batch.sampling.NOTE_KIND_MASK_MAT),
        ):
            out_kz = sampling_batch.sample_from_logits_batched(
                lg,
                [np.random.default_rng(0)],
                greedy=np.array([False]),
                temperature=np.array([1.0]),
                top_p=np.array([0.9]),
                kind_preserving_top_p=np.array([True]),
                note_kind_temperature=np.array([0.5]),
            )
            self.assertEqual(int(out_kz[0]), 64)
        # kp_sub=True with chosen kind having zero probs (148)
        # + non-kp row with note_kind_temperature != 1 and factored sum=0 (197->192, 200->202)
        bad_mask = np.zeros_like(sampling_batch.sampling.NOTE_KIND_MASK_MAT)
        bad_mask[4, 64] = 1.0  # redirects tap mass to kind 4 (no tap classes)
        with mock.patch.object(sampling_batch.sampling, "NOTE_KIND_MASK_MAT", bad_mask):
            out_sub0 = sampling_batch.sample_from_logits_batched(
                lg,
                [np.random.default_rng(0)],
                greedy=np.array([False]),
                temperature=np.array([1.0]),
                top_p=np.array([0.9]),
                kind_preserving_top_p=np.array([True]),
                note_kind_temperature=np.array([1.0]),
            )
            self.assertEqual(int(out_sub0[0]), 64)
            out_fk = sampling_batch.sample_from_logits_batched(
                lg,
                [np.random.default_rng(0)],
                greedy=np.array([False]),
                temperature=np.array([1.0]),
                top_p=np.array([1.0]),
                kind_preserving_top_p=np.array([False]),
                note_kind_temperature=np.array([0.5]),
            )
            self.assertEqual(int(out_fk[0]), 64)
        # sample_step_and_advance_state_batched with active_rows empty (261) and t >= max_gen_len (365->369)
        ch = _make_wave20d_charts(1, 2, seed=1)[0]

        class _TinyPrep:
            def __init__(self) -> None:
                self.real_b_cnt = 1
                self.b_cnt = 1
                self.max_n = 2
                self.ref_charts = [ch]
                self.generated_codes_pad = np.full((1, 1), -1, dtype=np.int64)
                self.consec_du_pad = np.zeros((1, 2), dtype=np.int64)

        tp = _TinyPrep()
        sampling_batch.sample_step_and_advance_state_batched(
            tp,
            0,
            ens_logits_np=lg,
            active_mask=np.array([False]),
            is_last_arr=np.array([False]),
            rngs=[np.random.default_rng(0)],
            rate_ctrls=[None],
            generated_lists=[[]],
            prev_tok_np=np.full((1, 1), constants.START_TOKEN_ID, dtype=np.int64),
            consec_du_hists=[[0]],
            holding_mat=np.zeros((1, 4), dtype=np.float32),
            last_active_mat=np.zeros((1, 4), dtype=np.float64),
            has_active_mat=np.zeros((1, 4), dtype=bool),
            foot_states=[hold_state.FootStanceState()],
            legal_np=np.ones((1, 256), dtype=bool),
            crossed_full_np=np.zeros((1, 256), dtype=np.float32),
            greedy=True,
            temperature=1.0,
            top_p=1.0,
            kind_preserving_top_p=False,
            hold_start_bias=0.0,
            enforce_validity=False,
            repetition_penalty_base=1.0,
            hold_chain_penalty=0.0,
            crossover_penalty=0.0,
            doublestep_penalty=0.0,
        )
        sampling_batch.sample_step_and_advance_state_batched(
            tp,
            1,
            ens_logits_np=lg,
            active_mask=np.array([True]),
            is_last_arr=np.array([True]),
            rngs=[np.random.default_rng(0)],
            rate_ctrls=[None],
            generated_lists=[[64]],
            prev_tok_np=np.full((1, 1), 64, dtype=np.int64),
            consec_du_hists=[[0, 0]],
            holding_mat=np.zeros((1, 4), dtype=np.float32),
            last_active_mat=np.zeros((1, 4), dtype=np.float64),
            has_active_mat=np.zeros((1, 4), dtype=bool),
            foot_states=[hold_state.FootStanceState()],
            legal_np=np.ones((1, 256), dtype=bool),
            crossed_full_np=np.zeros((1, 256), dtype=np.float32),
            greedy=True,
            temperature=1.0,
            top_p=1.0,
            kind_preserving_top_p=False,
            hold_start_bias=0.0,
            enforce_validity=False,
            repetition_penalty_base=1.0,
            hold_chain_penalty=0.0,
            crossover_penalty=0.0,
            doublestep_penalty=0.0,
        )
        # kp_sub=True with tp_k=1.0 (157->172) and kind_probs all ok
        out_tp1 = sampling_batch.sample_from_logits_batched(
            lg,
            [np.random.default_rng(0)],
            greedy=np.array([False]),
            temperature=np.array([1.0]),
            top_p=np.array([1.0]),
            kind_preserving_top_p=np.array([True]),
            note_kind_temperature=np.array([1.0]),
        )
        self.assertEqual(int(out_tp1[0]), 64)
        # kp_sub=True with empty trig chunk (105->183)
        out_nkp = sampling_batch.sample_from_logits_batched(
            lg,
            [np.random.default_rng(0)],
            greedy=np.array([False]),
            temperature=np.array([1.0]),
            top_p=np.array([0.0]),
            kind_preserving_top_p=np.array([False]),
            note_kind_temperature=np.array([1.0]),
        )
        self.assertEqual(int(out_nkp[0]), 64)


if __name__ == "__main__":
    unittest.main()
