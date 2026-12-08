from __future__ import annotations

import math
import unittest

import numpy as np
import torch

from stepcovnet.e2e_eval import scoring as e2e_scoring
from stepcovnet.selection import constants, hold_state
from stepcovnet.selection.evaluation import sampling


class SamplingTest(unittest.TestCase):
    def test_public_only_all_exports(self) -> None:
        self.assertTrue(all(not s.startswith("_") for s in sampling.__all__))
        for sym in sampling.__all__:
            self.assertTrue(hasattr(sampling, sym), sym)

    def test_validate_cache_and_incremental_support(self) -> None:
        self.assertEqual(sampling.validate_freerun_cache_mode("auto"), "auto")
        self.assertEqual(sampling.validate_freerun_cache_mode("exact"), "exact")
        self.assertEqual(sampling.validate_freerun_cache_mode("off"), "off")
        with self.assertRaises(ValueError):
            sampling.validate_freerun_cache_mode("bogus")

        class _Supported(torch.nn.Module):
            supports_freerun_cache = True

            def forward_step(self, x: torch.Tensor) -> torch.Tensor:
                return x

            def init_freerun_cache(self) -> dict:
                return {}

        self.assertTrue(sampling.supports_incremental_freerun_cache(_Supported()))
        self.assertFalse(
            sampling.supports_incremental_freerun_cache(torch.nn.Linear(2, 2))
        )

    def test_penalties_guards_and_sampling(self) -> None:
        rng = np.random.default_rng(7)
        logits = np.zeros(constants.N_ARROW_CLASSES, dtype=np.float64)
        logits[1] = 4.0
        out_rep = sampling.apply_itgpt_repetition_penalty(
            logits, [1, 2, 1, 2], base=1.5, window=4, min_ngram=2, max_ngram=2
        )
        self.assertEqual(out_rep.shape, logits.shape)

        choice = sampling.sample_from_logits(
            logits,
            rng,
            greedy=False,
            temperature=1.0,
            top_p=0.9,
            kind_preserving_top_p=True,
        )
        self.assertTrue(0 <= choice < constants.N_ARROW_CLASSES)

        holding = np.zeros(4, dtype=bool)
        beats = np.array([0.0, 0.5, 1.0, 1.5], dtype=np.float64)
        guarded = sampling.apply_short_hold_chain_guard(
            logits, [1, 2], beats, 2, holding, penalty=2.0
        )
        self.assertEqual(guarded.shape, logits.shape)

        fs = hold_state.FootStanceState()
        crossed = sampling.apply_crossover_penalty(
            logits, fs, penalty=1.0, step_beat=1.0, step_time_sec=0.5
        )
        self.assertEqual(crossed.shape, logits.shape)
        ds = sampling.apply_doublestep_penalty(logits, fs, penalty=1.0)
        self.assertEqual(ds.shape, logits.shape)

    def test_rate_controller_finalize_and_blend(self) -> None:
        spec = sampling.resolve_pad_rate_control_spec("Hard")
        self.assertEqual(len(spec), 3)
        self.assertEqual(
            sampling.resolve_pad_rate_control_spec("Challenge")[0], (0.065, 0.160)
        )
        ctrl = sampling.NoteKindRateController.for_difficulty("Challenge")
        self.assertAlmostEqual(ctrl.min_hold_gap_beats, 0.50)
        self.assertAlmostEqual(ctrl.min_raw_hold_prob, 0.06)
        raw = np.zeros(constants.N_ARROW_CLASSES, dtype=np.float64)
        holding = np.zeros(4, dtype=bool)
        adjusted = ctrl.apply(raw, holding=holding, delta_beat_next=0.5)
        self.assertEqual(adjusted.shape, raw.shape)
        ctrl.update(64)
        self.assertEqual(ctrl.steps, 1)

        rng = np.random.default_rng(11)
        picked = sampling.finalize_step_choice(
            raw,
            generated=[0],
            holding=holding,
            is_last_step=False,
            rng=rng,
            greedy=True,
            temperature=1.0,
            top_p=0.9,
            kind_preserving_top_p=True,
            hold_start_bias=0.0,
            enforce_validity=True,
            repetition_penalty_base=1.0,
        )
        self.assertTrue(0 <= picked < constants.N_ARROW_CLASSES)

        w = sampling.normalize_ensemble_weights(2, [3.0, 1.0])
        self.assertAlmostEqual(sum(w), 1.0)
        blended = sampling.blend_selection_logits(
            [
                np.zeros((2, constants.N_ARROW_CLASSES)),
                np.ones((2, constants.N_ARROW_CLASSES)),
            ],
            w,
            mode="logits",
        )
        self.assertEqual(blended.shape, (2, constants.N_ARROW_CLASSES))

    def test_repetition_penalty_logprob_floor_and_raw_logit_parity(self) -> None:
        history = [1, 2, 3, 4, 1, 2, 3]
        logprobs = np.full(constants.N_ARROW_CLASSES, -8.0, dtype=np.float32)
        logprobs[4] = float(math.log(0.99))
        out_lp = sampling.apply_itgpt_repetition_penalty(
            logprobs, history, base=1.5, window=10, min_ngram=4, max_ngram=4
        )
        # Repeat of [1, 2, 3] -> 4 is penalized by at least log(1.5) instead of vanishing near 0.
        self.assertLessEqual(
            float(out_lp[4]), float(logprobs[4]) - math.log(1.5) + 1e-5
        )
        self.assertLess(float(out_lp[4]), float(logprobs[4]) - 0.1)

        raw = np.zeros(constants.N_ARROW_CLASSES, dtype=np.float32)
        raw[4] = 6.0
        out_raw = sampling.apply_itgpt_repetition_penalty(
            raw, history, base=1.5, window=10, min_ngram=4, max_ngram=4
        )
        self.assertAlmostEqual(float(out_raw[4]), 6.0 / 1.5, places=5)

    def test_same_panel_streak_guard_escalation_hard_cap_and_disable(self) -> None:
        self.assertEqual(sampling.DEFAULT_STREAK_SOFT_START, 5)
        self.assertEqual(sampling.DEFAULT_STREAK_HARD_CAP, 6)

        left_tap = 64  # panel 0 ("1000")
        left_hold = 128  # panel 0 hold start ("2000")
        left_rel = 192  # panel 0 hold release ("3000")
        down_tap = 16  # panel 1 ("0100")
        jump = 80  # jump ("1100")
        logits = np.zeros(constants.N_ARROW_CLASSES, dtype=np.float32)

        # Streak < soft_start (5) leaves 2-4 note jacks completely untouched.
        out_short = sampling.apply_same_panel_streak_guard(logits, [left_tap] * 4)
        self.assertIs(out_short, logits)

        # Disabled when penalty <= 0.
        out_off = sampling.apply_same_panel_streak_guard(
            logits, [left_tap] * 12, penalty=0.0
        )
        self.assertIs(out_off, logits)

        # Soft penalty at streak == 5 strictly on left_tap panel.
        out_s5 = sampling.apply_same_panel_streak_guard(logits, [left_tap] * 5)
        self.assertAlmostEqual(float(out_s5[left_tap]), -1.5, places=5)
        self.assertAlmostEqual(float(out_s5[down_tap]), 0.0, places=5)
        self.assertAlmostEqual(float(out_s5[jump]), 0.0, places=5)
        self.assertAlmostEqual(float(out_s5[left_rel]), 0.0, places=5)

        # Hard cap at 6 blocks a 7th consecutive identical panel (both greedy and top_p).
        out_s6 = sampling.apply_same_panel_streak_guard(logits, [left_tap] * 6)
        self.assertAlmostEqual(float(out_s6[left_tap]), -20.0, places=5)
        self.assertAlmostEqual(float(out_s6[left_rel]), 0.0, places=5)

        conf_logits = np.full(constants.N_ARROW_CLASSES, -8.0, dtype=np.float32)
        conf_logits[left_tap] = float(math.log(0.999))
        conf_logits[down_tap] = -3.0
        holding = np.zeros(constants.N_PANELS, dtype=bool)
        for greedy_flag in (True, False):
            picked = sampling.finalize_step_choice(
                conf_logits,
                generated=[left_tap] * 6,
                holding=holding,
                is_last_step=False,
                rng=np.random.default_rng(0),
                greedy=greedy_flag,
                temperature=1.0,
                top_p=0.95,
                kind_preserving_top_p=True,
                hold_start_bias=0.0,
                enforce_validity=True,
                repetition_penalty_base=1.0,
            )
            self.assertEqual(picked, down_tap)

        # Fallback: when NO other valid choice exists, 7th left_tap is still allowed.
        only_left_logits = np.full(constants.N_ARROW_CLASSES, -1e9, dtype=np.float32)
        only_left_logits[left_tap] = 0.0
        picked_fallback = sampling.finalize_step_choice(
            only_left_logits,
            generated=[left_tap] * 6,
            holding=holding,
            is_last_step=False,
            rng=np.random.default_rng(0),
            greedy=True,
            temperature=1.0,
            top_p=0.95,
            kind_preserving_top_p=True,
            hold_start_bias=0.0,
            enforce_validity=True,
            repetition_penalty_base=1.0,
        )
        self.assertEqual(picked_fallback, left_tap)

        # Hold release (3000) after 6 panel-0 presses is NOT penalized and wins cleanly.
        rel_logits = np.full(constants.N_ARROW_CLASSES, -8.0, dtype=np.float32)
        rel_logits[left_rel] = 2.5
        rel_logits[down_tap] = 0.5
        holding_left = np.array([True, False, False, False], dtype=bool)
        picked_rel = sampling.finalize_step_choice(
            rel_logits,
            generated=[left_hold] + [left_tap] * 5,
            holding=holding_left,
            is_last_step=False,
            rng=np.random.default_rng(0),
            greedy=True,
            temperature=1.0,
            top_p=0.95,
            kind_preserving_top_p=True,
            hold_start_bias=0.0,
            enforce_validity=True,
            repetition_penalty_base=1.0,
        )
        self.assertEqual(picked_rel, left_rel)

        # Full 12-step rollout with confident left_tap never exceeds streak 6.
        for greedy_flag in (True, False):
            seq: list[int] = []
            rng = np.random.default_rng(42)
            for t in range(12):
                seq.append(
                    sampling.finalize_step_choice(
                        conf_logits,
                        generated=seq,
                        holding=holding,
                        is_last_step=(t == 11),
                        rng=rng,
                        greedy=greedy_flag,
                        temperature=1.0,
                        top_p=0.95,
                        kind_preserving_top_p=True,
                        hold_start_bias=0.0,
                        enforce_validity=True,
                        repetition_penalty_base=1.0,
                    )
                )
            self.assertLessEqual(e2e_scoring.max_same_panel_streak(np.asarray(seq)), 6)

    def test_compute_s1_hold_prior_bias(self) -> None:
        self.assertAlmostEqual(sampling.compute_s1_hold_prior_bias(None, 0), 0.0)
        probs = np.array([0.05, 0.25, 0.75, float("nan"), 1.5], dtype=np.float32)
        self.assertAlmostEqual(
            sampling.compute_s1_hold_prior_bias(probs, 0, alpha=0.0), 0.0
        )
        self.assertAlmostEqual(sampling.compute_s1_hold_prior_bias(probs, -1), 0.0)
        self.assertAlmostEqual(sampling.compute_s1_hold_prior_bias(probs, 99), 0.0)
        self.assertAlmostEqual(sampling.compute_s1_hold_prior_bias(probs, 3), 0.0)
        self.assertAlmostEqual(
            sampling.compute_s1_hold_prior_bias(probs, 1, alpha=1.0, center=0.25),
            0.0,
            places=5,
        )
        self.assertAlmostEqual(
            sampling.compute_s1_hold_prior_bias(probs, 0, alpha=1.0, center=0.25),
            -0.20,
            places=5,
        )
        self.assertAlmostEqual(
            sampling.compute_s1_hold_prior_bias(probs, 2, alpha=1.0, center=0.25),
            0.50,
            places=5,
        )
        self.assertAlmostEqual(
            sampling.compute_s1_hold_prior_bias(probs, 4, alpha=1.0, center=0.25),
            0.75,
            places=5,
        )

        # Positive Stage-1 hold prior increases hold probability over negative prior.
        logits = np.zeros(constants.N_ARROW_CLASSES, dtype=np.float32)
        holding = np.zeros(constants.N_PANELS, dtype=bool)
        hold_code = int(np.flatnonzero(constants.IS_HOLD_START_CLASS)[0])
        tap_code = 64  # single tap "1000"
        logits[tap_code] = 2.0
        logits[hold_code] = 1.7
        self.assertEqual(
            sampling.finalize_step_choice(
                logits,
                generated=[],
                holding=holding,
                is_last_step=False,
                rng=np.random.default_rng(0),
                greedy=True,
                temperature=1.0,
                top_p=0.95,
                kind_preserving_top_p=True,
                hold_start_bias=sampling.compute_s1_hold_prior_bias(probs, 0),
                enforce_validity=True,
                repetition_penalty_base=1.0,
            ),
            tap_code,
        )
        self.assertEqual(
            sampling.finalize_step_choice(
                logits,
                generated=[],
                holding=holding,
                is_last_step=False,
                rng=np.random.default_rng(0),
                greedy=True,
                temperature=1.0,
                top_p=0.95,
                kind_preserving_top_p=True,
                hold_start_bias=sampling.compute_s1_hold_prior_bias(probs, 2),
                enforce_validity=True,
                repetition_penalty_base=1.0,
            ),
            hold_code,
        )

    def test_note_kind_temperature_compat_sharpening_and_mask_safety(self) -> None:
        logits = np.full(constants.N_ARROW_CLASSES, -1e9, dtype=np.float32)
        tap_codes = [64, 16, 4, 1]  # equal within-kind arrow logits
        hold_codes = [128, 32, 8, 2]
        # Total tap prob ~ 0.70, total hold prob ~ 0.30 at T=1.0.
        for code in tap_codes:
            logits[code] = float(math.log(0.70 / 4.0))
        for code in hold_codes:
            logits[code] = float(math.log(0.30 / 4.0))

        # T_nk=1.0 must match default bit-for-bit across both top-p modes.
        for kp in (True, False):
            rng_a = np.random.default_rng(101)
            rng_b = np.random.default_rng(101)
            seq_a = [
                sampling.sample_from_logits(
                    logits,
                    rng_a,
                    greedy=False,
                    temperature=1.0,
                    top_p=0.95,
                    kind_preserving_top_p=kp,
                )
                for _ in range(32)
            ]
            seq_b = [
                sampling.sample_from_logits(
                    logits,
                    rng_b,
                    greedy=False,
                    temperature=1.0,
                    top_p=0.95,
                    kind_preserving_top_p=kp,
                    note_kind_temperature=1.0,
                )
                for _ in range(32)
            ]
            self.assertEqual(seq_a, seq_b)

        # T_nk < 1.0 sharpens note-kind marginals toward tap_codes without resurrecting
        # masked kinds and preserves uniform within-kind arrow choices when T_arrow=1.0.
        for kp in (True, False):
            rng = np.random.default_rng(202)
            draws = [
                sampling.sample_from_logits(
                    logits,
                    rng,
                    greedy=False,
                    temperature=1.0,
                    top_p=1.0,
                    kind_preserving_top_p=kp,
                    note_kind_temperature=0.4,
                )
                for _ in range(1500)
            ]
            self.assertTrue(all(c in tap_codes or c in hold_codes for c in draws))
            tap_frac = sum(1 for c in draws if c in tap_codes) / len(draws)
            # Theoretical: 0.7^(2.5) / (0.7^2.5 + 0.3^2.5) ~= 0.893 vs 0.70 at T_nk=1.0.
            self.assertGreater(tap_frac, 0.84)
            tap_counts = [draws.count(c) for c in tap_codes]
            self.assertGreater(min(tap_counts), 200)

        # Invalid T_nk (<= 0 or non-finite) must raise ValueError across greedy/top-p modes.
        for bad_t_nk in (0.0, -0.5, float("nan"), float("inf"), float("-inf")):
            for is_greedy in (False, True):
                with self.assertRaises(ValueError):
                    sampling.sample_from_logits(
                        logits,
                        np.random.default_rng(303),
                        greedy=is_greedy,
                        temperature=1.0,
                        top_p=0.95,
                        kind_preserving_top_p=True,
                        note_kind_temperature=bad_t_nk,
                    )

        # greedy=True with non-1.0 finite T_nk returns exact argmax.
        self.assertEqual(
            sampling.sample_from_logits(
                logits,
                np.random.default_rng(303),
                greedy=True,
                temperature=1.0,
                top_p=0.95,
                kind_preserving_top_p=True,
                note_kind_temperature=0.5,
            ),
            int(np.argmax(logits)),
        )

        # Very small positive T_nk selects top note kind across both top-p modes while
        # continuing to sample within-kind arrows.
        for kp in (True, False):
            rng_small = np.random.default_rng(303)
            small_draws = [
                sampling.finalize_step_choice(
                    logits,
                    generated=[],
                    holding=np.zeros(constants.N_PANELS, dtype=bool),
                    is_last_step=False,
                    rng=rng_small,
                    greedy=False,
                    temperature=1.0,
                    top_p=0.95,
                    kind_preserving_top_p=kp,
                    hold_start_bias=0.0,
                    enforce_validity=True,
                    repetition_penalty_base=1.0,
                    note_kind_temperature=1e-3,
                )
                for _ in range(200)
            ]
            self.assertTrue(all(c in tap_codes for c in small_draws))
            self.assertEqual(set(small_draws), set(tap_codes))

        # Independent T_arrow < 1.0 sharpens arrows within kind without flattening T_nk.
        skewed = logits.copy()
        skewed[64] = float(math.log(0.40))
        skewed[16] = float(math.log(0.10))
        skewed[4] = float(math.log(0.10))
        skewed[1] = float(math.log(0.10))
        rng_ind = np.random.default_rng(404)
        ind_draws = [
            sampling.sample_from_logits(
                skewed,
                rng_ind,
                greedy=False,
                temperature=0.25,
                top_p=0.95,
                kind_preserving_top_p=True,
                note_kind_temperature=2.0,
            )
            for _ in range(800)
        ]
        # T_nk=2.0 boosts hold_codes (> 0.30) while T_arrow=0.25 concentrates taps on 64.
        hold_frac = sum(1 for c in ind_draws if c in hold_codes) / len(ind_draws)
        tap_draws = [c for c in ind_draws if c in tap_codes]
        self.assertGreater(hold_frac, 0.35)
        self.assertGreater(tap_draws.count(64) / len(tap_draws), 0.90)

    def test_s1_slot_prob_gating_per_diff_prior_and_rate_control_bands(self) -> None:
        # Rate-control bands: default 'v4' parity vs reverted 'cp0' hold_min.
        self.assertEqual(
            sampling.resolve_pad_rate_control_spec("Easy")[0], (0.025, 0.095)
        )
        with sampling.rate_control_bands_scope("cp0"):
            self.assertEqual(
                sampling.resolve_pad_rate_control_spec("Easy")[0], (0.015, 0.045)
            )
            ctrl_cp0 = sampling.NoteKindRateController.for_difficulty("Challenge")
            self.assertEqual((ctrl_cp0.hold_min, ctrl_cp0.hold_max), (0.025, 0.085))
        self.assertEqual(
            sampling.resolve_pad_rate_control_spec("Easy")[0], (0.025, 0.095)
        )
        with self.assertRaises(ValueError):
            sampling.validate_rate_control_bands("invalid_preset")

        # Per-difficulty s1_hold_prior calibration.
        self.assertEqual(
            sampling.resolve_s1_hold_prior_params("easy", per_difficulty=False),
            (1.0, 0.25),
        )
        self.assertEqual(
            sampling.resolve_s1_hold_prior_params("beginner", per_difficulty=True),
            (0.0, 0.25),
        )
        self.assertEqual(
            sampling.resolve_s1_hold_prior_params("easy", per_difficulty=True),
            (1.0, 0.12),
        )
        self.assertEqual(
            sampling.resolve_s1_hold_prior_params("medium", per_difficulty=True),
            (1.0, 0.18),
        )

        # s1_slot_prob gating attenuates weak borderline slots and preserves strong ones.
        hs = np.array([0.60, 0.60, 0.60], dtype=np.float32)
        sp = np.array([0.55, 0.725, 0.92], dtype=np.float32)
        self.assertIs(sampling.calibrate_s1_hold_start_probs(hs, sp, slot_gate=0.0), hs)
        cal = sampling.calibrate_s1_hold_start_probs(
            hs, sp, slot_gate=0.80, slot_gate_width=0.15
        )
        assert cal is not None
        np.testing.assert_allclose(
            cal, np.array([0.0, 0.30, 0.60], dtype=np.float32), atol=1e-5
        )
        self.assertAlmostEqual(
            sampling.compute_s1_hold_prior_bias(
                hs, 0, alpha=1.0, center=0.25, s1_slot_probs=sp, slot_gate=0.80
            ),
            -0.25,
            places=5,
        )
        self.assertAlmostEqual(
            sampling.compute_s1_hold_prior_bias(
                hs, 2, alpha=1.0, center=0.25, s1_slot_probs=sp, slot_gate=0.80
            ),
            0.35,
            places=5,
        )

        # finalize_step_choice optional s1_slot_penalty damps holds/jumps on low slot_prob.
        logits = np.full(constants.N_ARROW_CLASSES, -1e9, dtype=np.float32)
        logits[64] = 1.0  # single tap
        logits[80] = 1.3  # jump
        chosen_high = sampling.finalize_step_choice(
            logits,
            generated=[],
            holding=np.zeros(constants.N_PANELS, dtype=bool),
            is_last_step=False,
            rng=np.random.default_rng(0),
            greedy=True,
            temperature=1.0,
            top_p=0.95,
            kind_preserving_top_p=True,
            hold_start_bias=0.0,
            enforce_validity=True,
            repetition_penalty_base=1.0,
            s1_slot_prob=0.95,
            s1_slot_gate=0.80,
            s1_slot_penalty=1.0,
        )
        chosen_low = sampling.finalize_step_choice(
            logits,
            generated=[],
            holding=np.zeros(constants.N_PANELS, dtype=bool),
            is_last_step=False,
            rng=np.random.default_rng(0),
            greedy=True,
            temperature=1.0,
            top_p=0.95,
            kind_preserving_top_p=True,
            hold_start_bias=0.0,
            enforce_validity=True,
            repetition_penalty_base=1.0,
            s1_slot_prob=0.55,
            s1_slot_gate=0.80,
            s1_slot_penalty=1.0,
        )
        self.assertEqual(chosen_high, 80)
        self.assertEqual(chosen_low, 64)

    def test_signed_crossover_bonus_parity_raw_prob_gate_and_doublestep_guard(
        self,
    ) -> None:
        # Stance: L=0, R=2, last_foot='R' -> next is L; tapping R(1) crosses (L=3 > R=2).
        fs_cross = hold_state.FootStanceState(
            last_foot="R",
            foot_l_panel=0,
            foot_r_panel=2,
            prev_panel=2,
        )
        logits = np.full(constants.N_ARROW_CLASSES, -1e9, dtype=np.float32)
        logits[64] = float(math.log(0.55))  # L tap (uncrossed)
        logits[16] = float(math.log(0.25))  # D tap (uncrossed)
        logits[1] = float(math.log(0.10))  # R tap (crossed, raw_p >= 0.04)
        logits[2] = float(math.log(0.10))  # R hold-start (crossed, NOT single tap)

        # (a) 0.0 exact no-op parity.
        self.assertIs(
            sampling.apply_crossover_penalty(logits, fs_cross, penalty=0.0), logits
        )
        scored_zero = sampling.score_step_logits(
            logits,
            generated=[],
            holding=np.zeros(constants.N_PANELS, dtype=bool),
            is_last_step=False,
            hold_start_bias=0.0,
            enforce_validity=True,
            repetition_penalty_base=1.0,
            foot_state=fs_cross,
            crossover_penalty=0.0,
        )
        np.testing.assert_array_equal(scored_zero, logits)

        # Positive penalty preserves existing behavior (penalizes crossed tap & hold-start).
        out_pos = sampling.apply_crossover_penalty(logits, fs_cross, penalty=1.5)
        self.assertAlmostEqual(float(out_pos[1] - logits[1]), -1.5, places=5)
        self.assertAlmostEqual(float(out_pos[2] - logits[2]), -1.5, places=5)
        self.assertAlmostEqual(float(out_pos[64] - logits[64]), 0.0, places=5)

        # Negative penalty boosts ONLY eligible crossed single-tap with raw_p >= 0.04.
        out_neg = sampling.apply_crossover_penalty(logits, fs_cross, penalty=-1.5)
        self.assertAlmostEqual(float(out_neg[1] - logits[1]), 1.5, places=5)
        self.assertAlmostEqual(float(out_neg[2] - logits[2]), 0.0, places=5)
        self.assertAlmostEqual(float(out_neg[64] - logits[64]), 0.0, places=5)
        self.assertAlmostEqual(float(out_neg[16] - logits[16]), 0.0, places=5)

        # precomputed_crossed_mask parity with score_step_logits.
        crossed_mask = np.zeros(constants.N_ARROW_CLASSES, dtype=np.float32)
        crossed_mask[1] = 1.0
        crossed_mask[2] = 1.0
        scored_neg = sampling.score_step_logits(
            logits,
            generated=[],
            holding=np.zeros(constants.N_PANELS, dtype=bool),
            is_last_step=False,
            hold_start_bias=0.0,
            enforce_validity=True,
            repetition_penalty_base=1.0,
            foot_state=fs_cross,
            crossover_penalty=-1.5,
            precomputed_crossed_mask=crossed_mask,
        )
        np.testing.assert_allclose(scored_neg, out_neg, atol=1e-6)

        # (c) raw_p < 0.04 candidate is NEVER boosted.
        low_p_logits = np.full(constants.N_ARROW_CLASSES, -1e9, dtype=np.float32)
        low_p_logits[64] = float(math.log(0.97))
        low_p_logits[1] = float(math.log(0.03))
        self.assertIs(
            sampling.apply_crossover_penalty(low_p_logits, fs_cross, penalty=-2.0),
            low_p_logits,
        )

        # (d) Hold-coincident doublestep crossed candidate is NEVER boosted.
        # L pinned on U(2), last_foot='R' on R(3) -> tapping L(64) forces chosen='R' (doublestep!).
        fs_ds_cross = hold_state.FootStanceState(
            last_foot="R",
            foot_l_panel=2,
            foot_r_panel=3,
            held_owner=((2, "L"),),
            prev_panel=3,
        )
        ds_logits = np.full(constants.N_ARROW_CLASSES, -1e9, dtype=np.float32)
        ds_logits[64] = float(math.log(0.25))  # crossed AND doublestep
        ds_logits[16] = float(math.log(0.75))  # uncrossed doublestep
        self.assertIs(
            sampling.apply_crossover_penalty(ds_logits, fs_ds_cross, penalty=-2.0),
            ds_logits,
        )

        # Same hold, but last_foot='L' -> tapping L(64) uses R (non-doublestep crossover!) -> boosted.
        fs_legal_cross = hold_state.FootStanceState(
            last_foot="L",
            foot_l_panel=2,
            foot_r_panel=3,
            held_owner=((2, "L"),),
            prev_panel=2,
        )
        out_hold_cross = sampling.apply_crossover_penalty(
            ds_logits, fs_legal_cross, penalty=-2.0
        )
        self.assertAlmostEqual(float(out_hold_cross[64] - ds_logits[64]), 2.0, places=5)
        self.assertAlmostEqual(float(out_hold_cross[16] - ds_logits[16]), 0.0, places=5)

    def test_signed_crossover_bonus_k4_symmetry(self) -> None:
        rng = np.random.default_rng(987)
        logits = rng.standard_normal(constants.N_ARROW_CLASSES).astype(np.float32)
        states_and_holds = (
            (
                hold_state.FootStanceState(
                    last_foot="R", foot_l_panel=0, foot_r_panel=2, prev_panel=2
                ),
                np.zeros(constants.N_PANELS, dtype=np.float32),
            ),
            (
                hold_state.FootStanceState(
                    last_foot="L",
                    foot_l_panel=2,
                    foot_r_panel=3,
                    held_owner=((2, "L"),),
                    prev_panel=2,
                ),
                np.array([0.0, 0.0, 1.0, 0.0], dtype=np.float32),
            ),
            (
                hold_state.FootStanceState(
                    last_foot="R",
                    foot_l_panel=2,
                    foot_r_panel=3,
                    held_owner=((2, "L"),),
                    prev_panel=3,
                ),
                np.array([0.0, 0.0, 1.0, 0.0], dtype=np.float32),
            ),
            (
                hold_state.FootStanceState(
                    last_foot=None, foot_l_panel=0, foot_r_panel=1, prev_panel=None
                ),
                np.zeros(constants.N_PANELS, dtype=np.float32),
            ),
        )
        for st, holding in states_and_holds:
            legal = hold_state.valid_action_mask(holding, is_last_step=False)
            orig_out = sampling.apply_crossover_penalty(
                logits, st, penalty=-1.5, legal_mask=legal
            )
            ctrl_orig = sampling.NoteKindRateController.for_difficulty(
                "Challenge", crossover_deadband=1.5, apply_note_kind=False
            )
            ctrl_orig_out = ctrl_orig.apply(
                logits,
                holding=holding,
                delta_beat_next=0.5,
                foot_state=st,
                legal_mask=legal,
            )
            for mode in range(4):
                p_perm = constants.MIRROR_PANEL_PERMS[mode]
                a_perm = constants.MIRROR_TABLES[mode]
                swap_lr = mode in (1, 3)

                def _swap_foot(f: str | None, *, do_swap: bool = swap_lr) -> str | None:
                    if not do_swap or f not in ("L", "R"):
                        return f
                    return "R" if f == "L" else "L"

                mir_l = st.foot_r_panel if swap_lr else st.foot_l_panel
                mir_r = st.foot_l_panel if swap_lr else st.foot_r_panel
                mir_st = hold_state.FootStanceState(
                    last_foot=_swap_foot(st.last_foot),
                    foot_l_panel=int(p_perm[mir_l]) if mir_l is not None else None,
                    foot_r_panel=int(p_perm[mir_r]) if mir_r is not None else None,
                    held_owner=tuple(
                        sorted(
                            (int(p_perm[p_h]), _swap_foot(owner) or owner)
                            for p_h, owner in st.held_owner
                        )
                    ),
                    prev_panel=(
                        int(p_perm[st.prev_panel])
                        if st.prev_panel is not None
                        else None
                    ),
                )
                mir_logits = hold_state.mirror_class_distribution(logits, mode)
                mir_holding = hold_state.mirror_panel_features(holding, mode)
                mir_legal = hold_state.valid_action_mask(
                    mir_holding, is_last_step=False
                )
                mir_out = sampling.apply_crossover_penalty(
                    mir_logits, mir_st, penalty=-1.5, legal_mask=mir_legal
                )
                np.testing.assert_allclose(mir_out[a_perm], orig_out, atol=1e-6)

                ctrl_mir = sampling.NoteKindRateController.for_difficulty(
                    "Challenge", crossover_deadband=1.5, apply_note_kind=False
                )
                ctrl_mir_out = ctrl_mir.apply(
                    mir_logits,
                    holding=mir_holding,
                    delta_beat_next=0.5,
                    foot_state=mir_st,
                    legal_mask=mir_legal,
                )
                np.testing.assert_allclose(
                    ctrl_mir_out[a_perm], ctrl_orig_out, atol=1e-6
                )

    def test_crossover_deadband_controller_ramps_and_shuts_off(self) -> None:
        with self.assertRaises(ValueError):
            sampling.validate_crossover_deadband(-0.1)
        with self.assertRaises(ValueError):
            sampling.validate_crossover_deadband(float("nan"))

        fs_cross = hold_state.FootStanceState(
            last_foot="R", foot_l_panel=0, foot_r_panel=2, prev_panel=2
        )
        holding = np.zeros(constants.N_PANELS, dtype=np.float32)
        logits = np.full(constants.N_ARROW_CLASSES, -1e9, dtype=np.float32)
        logits[64] = float(math.log(0.75))
        logits[1] = float(math.log(0.25))  # crossed tap, raw_p >= 0.04

        # Disabled (0.0) is an exact no-op on crossovers.
        ctrl_off = sampling.NoteKindRateController.for_difficulty(
            "Challenge", crossover_deadband=0.0, apply_note_kind=False
        )
        self.assertIs(
            ctrl_off.apply(
                logits, holding=holding, delta_beat_next=0.5, foot_state=fs_cross
            ),
            logits,
        )

        # Enabled deadband boosts crossed tap while running rate < crossover_min (0.16).
        ctrl = sampling.NoteKindRateController.for_difficulty(
            "Challenge", crossover_deadband=1.5, apply_note_kind=False
        )
        boosted = ctrl.apply(
            logits, holding=holding, delta_beat_next=0.5, foot_state=fs_cross
        )
        self.assertAlmostEqual(float(boosted[1] - logits[1]), 1.5, places=5)
        self.assertAlmostEqual(float(boosted[64] - logits[64]), 0.0, places=5)

        # Non-single-press (jump=80) does not increment single_steps or crossovers.
        ctrl.update(80, is_crossover=True)
        self.assertEqual(ctrl.n_single_steps, 0)
        self.assertEqual(ctrl.n_crossovers, 0)

        # Feed single steps reaching Challenge target (>= 0.16): deadband shuts off cleanly.
        for i in range(60):
            ctrl.update(1 if i % 5 == 0 else 64, is_crossover=(i % 5 == 0))
        self.assertEqual(ctrl.n_single_steps, 60)
        self.assertEqual(ctrl.n_crossovers, 12)
        self.assertIs(
            ctrl.apply(
                logits, holding=holding, delta_beat_next=0.5, foot_state=fs_cross
            ),
            logits,
        )

    def test_s1_hold_guided_rate_controller_bands_gate_k4_and_parity(self) -> None:
        for bad in (-0.1, 1.1, float("nan"), float("inf")):
            with self.assertRaises(ValueError):
                sampling.validate_s1_hold_rate_control(bad)
            with self.assertRaises(ValueError):
                sampling.validate_s1_hold_rc_gate(bad)

        holding = np.zeros(constants.N_PANELS, dtype=np.float32)
        logits = np.full(constants.N_ARROW_CLASSES, -4.0, dtype=np.float32)
        logits[64] = 1.0  # single tap ("1000")
        logits[128] = 0.2  # single hold start ("2000"), raw prob >= 0.06
        logits[2] = 0.2  # single hold start ("0002")

        # (a) Default 0.0 strength and 0.0 gate are bit-exact identical to baseline.
        hp_high = np.full(10, 0.32, dtype=np.float32)
        hp_low = np.full(10, 0.005, dtype=np.float32)
        ctrl_base = sampling.NoteKindRateController.for_difficulty("Challenge")
        ctrl_zero = sampling.NoteKindRateController.for_difficulty(
            "Challenge",
            s1_hold_start_probs=hp_high,
            s1_hold_rate_control=0.0,
            s1_hold_rc_gate=0.0,
        )
        self.assertEqual(
            (ctrl_zero.hold_min, ctrl_zero.hold_max),
            (ctrl_base.hold_min, ctrl_base.hold_max),
        )
        out_base = ctrl_base.apply(logits, holding=holding, delta_beat_next=1.0)
        out_zero = ctrl_zero.apply(
            logits, holding=holding, delta_beat_next=1.0, s1_hold_prob=0.0
        )
        np.testing.assert_array_equal(out_zero, out_base)

        # Missing / non-finite s1_hold_start_probs gracefully falls back to base band.
        self.assertEqual(
            sampling.resolve_s1_hold_rate_bands(0.065, 0.160, None, strength=1.0),
            (0.065, 0.160),
        )
        self.assertEqual(
            sampling.resolve_s1_hold_rate_bands(
                0.065, 0.160, np.array([np.nan, np.inf]), strength=1.0
            ),
            (0.065, 0.160),
        )

        # (b) High mean(s1_hp) lifts hold_max (even under cp0) & avoids downward clamp;
        # low mean(s1_hp) drops hold_min & avoids false hold boosts.
        with sampling.rate_control_bands_scope("cp0"):
            ctrl_cp0_base = sampling.NoteKindRateController.for_difficulty("Challenge")
            ctrl_cp0_high = sampling.NoteKindRateController.for_difficulty(
                "Challenge",
                s1_hold_start_probs=hp_high,
                s1_hold_rate_control=1.0,
            )
            self.assertGreater(ctrl_cp0_high.hold_max, ctrl_cp0_base.hold_max)
            self.assertGreater(ctrl_cp0_high.hold_max, 0.30)

        ctrl_high = sampling.NoteKindRateController.for_difficulty(
            "Challenge",
            s1_hold_start_probs=hp_high,
            s1_hold_rate_control=1.0,
        )
        self.assertGreater(ctrl_high.hold_max, ctrl_base.hold_max)
        # Simulate hold-heavy history (h_rate ~ 0.22 > v4 hold_max 0.160, < 0.34):
        # baseline clamps holds downward, while high-s1 controller does not.
        for ctrl_i in (ctrl_base, ctrl_high):
            ctrl_i.steps = 100
            ctrl_i.n_holds = 22
            ctrl_i.n_jumps = 5
        clamped_base = ctrl_base.apply(logits, holding=holding, delta_beat_next=1.0)
        unclamped_high = ctrl_high.apply(logits, holding=holding, delta_beat_next=1.0)
        self.assertLess(float(clamped_base[128] - logits[128]), -0.5)
        self.assertAlmostEqual(float(unclamped_high[128] - logits[128]), 0.0, places=6)

        ctrl_low_base = sampling.NoteKindRateController.for_difficulty("Challenge")
        ctrl_low_s1 = sampling.NoteKindRateController.for_difficulty(
            "Challenge",
            s1_hold_start_probs=hp_low,
            s1_hold_rate_control=1.0,
        )
        ctrl_low_base.steps = 50
        ctrl_low_base.n_holds = 0
        ctrl_low_base.n_jumps = 3
        ctrl_low_s1.steps = 50
        ctrl_low_s1.n_holds = 0
        ctrl_low_s1.n_jumps = 3
        boosted_false = ctrl_low_base.apply(
            logits, holding=holding, delta_beat_next=1.0
        )
        calm_low = ctrl_low_s1.apply(logits, holding=holding, delta_beat_next=1.0)
        self.assertGreater(float(boosted_false[128] - logits[128]), 1.0)
        self.assertAlmostEqual(float(calm_low[128] - logits[128]), 0.0, places=6)

        # (c) Per-step gate blocks h_delta > 0 when s1_hp[t] < gate, allows >= gate,
        # and still allows negative h_delta < 0 when over-holding.
        ctrl_gated = sampling.NoteKindRateController.for_difficulty(
            "Challenge",
            s1_hold_start_probs=hp_high,
            s1_hold_rate_control=0.5,
            s1_hold_rc_gate=0.05,
        )
        ctrl_gated.n_jumps = 3  # isolate hold delta from jump delta
        ctrl_gated.steps = 20
        gated_off = ctrl_gated.apply(
            logits, holding=holding, delta_beat_next=1.0, s1_hold_prob=0.01
        )
        np.testing.assert_array_equal(gated_off, logits)
        gated_nan = ctrl_gated.apply(
            logits, holding=holding, delta_beat_next=1.0, s1_hold_prob=float("nan")
        )
        np.testing.assert_array_equal(gated_nan, logits)
        gated_on = ctrl_gated.apply(
            logits, holding=holding, delta_beat_next=1.0, s1_hold_prob=0.25
        )
        self.assertGreater(float(gated_on[128] - logits[128]), 0.5)

        ctrl_gated.n_holds = 40
        ctrl_gated.steps = 50
        neg_not_gated = ctrl_gated.apply(
            logits, holding=holding, delta_beat_next=1.0, s1_hold_prob=0.0
        )
        self.assertLess(float(neg_not_gated[128] - logits[128]), -0.5)

        # (d) Klein-4 equivariance and hard validity preservation.
        ctrl_k4 = sampling.NoteKindRateController.for_difficulty(
            "Challenge",
            s1_hold_start_probs=hp_high,
            s1_hold_rate_control=1.0,
            s1_hold_rc_gate=0.05,
        )
        orig_out = ctrl_k4.apply(
            logits, holding=holding, delta_beat_next=1.0, s1_hold_prob=0.25
        )
        for mode in range(4):
            a_perm = constants.MIRROR_TABLES[mode]
            mir_logits = hold_state.mirror_class_distribution(logits, mode)
            mir_holding = hold_state.mirror_panel_features(holding, mode)
            mir_out = ctrl_k4.apply(
                mir_logits, holding=mir_holding, delta_beat_next=1.0, s1_hold_prob=0.25
            )
            np.testing.assert_allclose(mir_out[a_perm], orig_out, atol=1e-6)

        picked = sampling.finalize_step_choice(
            orig_out,
            generated=[64],
            holding=np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32),
            is_last_step=True,
            rng=np.random.default_rng(7),
            greedy=False,
            temperature=1.0,
            top_p=0.95,
            kind_preserving_top_p=True,
            hold_start_bias=0.0,
            enforce_validity=True,
            repetition_penalty_base=1.0,
        )
        self.assertTrue(
            bool(
                hold_state.valid_action_mask(
                    np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32),
                    is_last_step=True,
                )[picked]
            )
        )

    def test_cp0_hihold_presets_preserve_cp0_floor_and_relax_hold_max_only(
        self,
    ) -> None:
        expected_cp0 = {
            "beginner": ((0.0, 0.010), (0.010, 0.040), 1),
            "easy": ((0.015, 0.045), (0.015, 0.050), 1),
            "medium": ((0.035, 0.080), (0.030, 0.065), 2),
            "hard": ((0.045, 0.095), (0.035, 0.075), 3),
            "challenge": ((0.025, 0.085), (0.040, 0.085), 3),
        }
        expected_hihold_max = {
            "beginner": 0.03,
            "easy": 0.10,
            "medium": 0.18,
            "hard": 0.22,
            "challenge": 0.22,
        }
        expected_hihold2_max = {
            "beginner": 0.04,
            "easy": 0.14,
            "medium": 0.25,
            "hard": 0.28,
            "challenge": 0.28,
        }

        for diff, (cp0_hold, cp0_jump, cp0_cap) in expected_cp0.items():
            self.assertEqual(
                sampling.resolve_pad_rate_control_spec(diff, bands="cp0"),
                (cp0_hold, cp0_jump, cp0_cap),
            )
            hi1_hold, hi1_jump, hi1_cap = sampling.resolve_pad_rate_control_spec(
                diff, bands="cp0_hihold"
            )
            self.assertEqual(hi1_hold[0], cp0_hold[0])
            self.assertAlmostEqual(hi1_hold[1], expected_hihold_max[diff], places=8)
            self.assertEqual(hi1_jump, cp0_jump)
            self.assertEqual(hi1_cap, cp0_cap)

            hi2_hold, hi2_jump, hi2_cap = sampling.resolve_pad_rate_control_spec(
                diff, bands="cp0_hihold2"
            )
            self.assertEqual(hi2_hold[0], cp0_hold[0])
            self.assertAlmostEqual(hi2_hold[1], expected_hihold2_max[diff], places=8)
            self.assertEqual(hi2_jump, cp0_jump)
            self.assertEqual(hi2_cap, cp0_cap)

        logits = np.zeros((constants.N_ARROW_CLASSES,), dtype=np.float32)
        logits[64] = 2.0
        logits[128] = 1.5
        holding = np.zeros((constants.N_PANELS,), dtype=np.float32)

        # At hold_rate ~= 0.18 on Challenge: cp0 clamps downward, while cp0_hihold /
        # cp0_hihold2 do not penalize holds.
        for preset, expect_clamped in (
            ("cp0", True),
            ("cp0_hihold", False),
            ("cp0_hihold2", False),
        ):
            with sampling.rate_control_bands_scope(preset):
                ctrl = sampling.NoteKindRateController.for_difficulty("Challenge")
                ctrl.steps = 10000
                ctrl.n_holds = 1800
                ctrl.n_jumps = 500
                out = ctrl.apply(logits, holding=holding, delta_beat_next=1.0)
                delta = float(out[128] - logits[128])
                if expect_clamped:
                    self.assertLess(delta, -0.5)
                else:
                    self.assertAlmostEqual(delta, 0.0, places=6)

        # Excessive hold rates above each raised ceiling are still penalized.
        for preset, excess_holds in (
            ("cp0_hihold", 2500),
            ("cp0_hihold2", 3200),
        ):
            ctrl = sampling.NoteKindRateController.for_difficulty(
                "Challenge", bands=preset
            )
            ctrl.steps = 10000
            ctrl.n_holds = excess_holds
            ctrl.n_jumps = 500
            out = ctrl.apply(logits, holding=holding, delta_beat_next=1.0)
            self.assertLess(float(out[128] - logits[128]), -0.5)

    def test_s1_hold_prior_jump_guard_modes(self) -> None:
        def _softmax(x: np.ndarray) -> np.ndarray:
            y = x.astype(np.float64) - float(np.max(x))
            e = np.exp(y)
            return e / float(np.sum(e))

        with self.assertRaises(ValueError):
            sampling.validate_s1_hold_prior_jump_guard("bad_mode")

        tap_code = 64  # single tap "1000"
        hold_code = 128  # single hold-start "2000"
        hold_end_code = 192  # hold-end "3000"
        jump_code = 80  # pure jump "1100"
        holding = np.zeros(constants.N_PANELS, dtype=bool)

        # Controlled pre-prior logits: P(tap)=0.35, P(hold_start)=0.15, P(hold_end)=0.10, P(jump)=0.40.
        logits = np.full(constants.N_ARROW_CLASSES, -1e9, dtype=np.float32)
        logits[tap_code] = float(math.log(0.35))
        logits[hold_code] = float(math.log(0.15))
        logits[hold_end_code] = float(math.log(0.10))
        logits[jump_code] = float(math.log(0.40))

        delta = 1.2
        neg_delta = -0.8

        # 1. "none" matches legacy additive bias exactly for positive and negative delta.
        none_pos = sampling.apply_s1_hold_prior_with_jump_guard(
            logits, delta, jump_guard="none"
        )
        legacy_pos = sampling.score_step_logits(
            logits,
            generated=[],
            holding=holding,
            is_last_step=False,
            hold_start_bias=delta,
            enforce_validity=False,
            repetition_penalty_base=1.0,
            hold_chain_penalty=0.0,
            streak_penalty=0.0,
        )
        np.testing.assert_array_equal(none_pos, legacy_pos)
        scored_none = sampling.score_step_logits(
            logits,
            generated=[],
            holding=holding,
            is_last_step=False,
            hold_start_bias=0.2,
            s1_hold_prior_bias=neg_delta,
            s1_hold_prior_jump_guard="none",
            enforce_validity=True,
            repetition_penalty_base=1.0,
            hold_chain_penalty=0.0,
            streak_penalty=0.0,
        )
        scored_legacy = sampling.score_step_logits(
            logits,
            generated=[],
            holding=holding,
            is_last_step=False,
            hold_start_bias=0.2 + neg_delta,
            enforce_validity=True,
            repetition_penalty_base=1.0,
            hold_chain_penalty=0.0,
            streak_penalty=0.0,
        )
        np.testing.assert_array_equal(scored_none, scored_legacy)

        # 2. "scale_non_jump": positive delta scaled by (1 - p_jump), negative unchanged.
        scaled = sampling.apply_s1_hold_prior_with_jump_guard(
            logits, delta, jump_guard="scale_non_jump"
        )
        self.assertAlmostEqual(
            float(scaled[hold_code] - logits[hold_code]),
            delta * (1.0 - 0.40),
            places=5,
        )
        self.assertAlmostEqual(float(scaled[jump_code] - logits[jump_code]), 0.0)
        scaled_neg = sampling.apply_s1_hold_prior_with_jump_guard(
            logits, neg_delta, jump_guard="scale_non_jump"
        )
        self.assertAlmostEqual(
            float(scaled_neg[hold_code] - logits[hold_code]), neg_delta, places=5
        )

        # 3. "gate_jump": positive delta zeroed when p_jump > p_hold_start, applied otherwise.
        gated = sampling.apply_s1_hold_prior_with_jump_guard(
            logits, delta, jump_guard="gate_jump"
        )
        np.testing.assert_array_equal(gated, logits)
        gated_neg = sampling.apply_s1_hold_prior_with_jump_guard(
            logits, neg_delta, jump_guard="gate_jump"
        )
        self.assertAlmostEqual(
            float(gated_neg[hold_code] - logits[hold_code]), neg_delta, places=5
        )
        logits_hs_dom = logits.copy()
        logits_hs_dom[hold_code] = float(math.log(0.55))
        logits_hs_dom[jump_code] = float(math.log(0.20))
        ungated = sampling.apply_s1_hold_prior_with_jump_guard(
            logits_hs_dom, delta, jump_guard="gate_jump"
        )
        self.assertAlmostEqual(
            float(ungated[hold_code] - logits_hs_dom[hold_code]), delta, places=5
        )

        # 4. "preserve_jump_odds": P(jump) strictly invariant while P(hold_start) boosts from tap.
        p_before = _softmax(logits)
        pres = sampling.apply_s1_hold_prior_with_jump_guard(
            logits, delta, jump_guard="preserve_jump_odds"
        )
        p_after = _softmax(pres)
        self.assertLess(
            abs(
                float(p_after[constants.IS_JUMP_CLASS].sum())
                - float(p_before[constants.IS_JUMP_CLASS].sum())
            ),
            1e-5,
        )
        self.assertGreater(
            float(p_after[constants.IS_HOLD_START_CLASS].sum()),
            float(p_before[constants.IS_HOLD_START_CLASS].sum()) + 0.05,
        )
        self.assertLess(float(p_after[tap_code]), float(p_before[tap_code]))

        # Random dense 256-class logits with enforce_validity=True also preserves P(jump).
        rng = np.random.default_rng(7)
        dense_logits = rng.standard_normal(constants.N_ARROW_CLASSES).astype(np.float32)
        base_scored = sampling.score_step_logits(
            dense_logits,
            generated=[],
            holding=holding,
            is_last_step=False,
            hold_start_bias=0.0,
            enforce_validity=True,
            repetition_penalty_base=1.0,
            hold_chain_penalty=0.0,
            streak_penalty=0.0,
        )
        pres_scored = sampling.score_step_logits(
            dense_logits,
            generated=[],
            holding=holding,
            is_last_step=False,
            hold_start_bias=0.0,
            s1_hold_prior_bias=1.5,
            s1_hold_prior_jump_guard="preserve_jump_odds",
            enforce_validity=True,
            repetition_penalty_base=1.0,
            hold_chain_penalty=0.0,
            streak_penalty=0.0,
        )
        p_dense_before = _softmax(base_scored)
        p_dense_after = _softmax(pres_scored)
        self.assertLess(
            abs(
                float(p_dense_after[constants.IS_JUMP_CLASS].sum())
                - float(p_dense_before[constants.IS_JUMP_CLASS].sum())
            ),
            1e-5,
        )
        self.assertGreater(
            float(p_dense_after[constants.IS_HOLD_START_CLASS].sum()),
            float(p_dense_before[constants.IS_HOLD_START_CLASS].sum()) + 0.01,
        )

        # Jump-dominant slot where legacy "none" flips jump -> hold_start, while guard keeps jump.
        logits_flip = np.full(constants.N_ARROW_CLASSES, -1e9, dtype=np.float32)
        logits_flip[jump_code] = 2.0
        logits_flip[hold_code] = 1.6
        logits_flip[tap_code] = 0.5
        s1_probs = np.array([0.90], dtype=np.float32)
        bias_hi = sampling.compute_s1_hold_prior_bias(
            s1_probs, 0, alpha=1.0, center=0.25
        )
        picked_legacy = sampling.finalize_step_choice(
            logits_flip,
            generated=[],
            holding=holding,
            is_last_step=False,
            rng=np.random.default_rng(0),
            greedy=True,
            temperature=1.0,
            top_p=0.95,
            kind_preserving_top_p=True,
            hold_start_bias=0.0,
            s1_hold_prior_bias=bias_hi,
            s1_hold_prior_jump_guard="none",
            enforce_validity=True,
            repetition_penalty_base=1.0,
            hold_chain_penalty=0.0,
            streak_penalty=0.0,
        )
        self.assertEqual(picked_legacy, hold_code)
        for guard_mode in ("scale_non_jump", "gate_jump", "preserve_jump_odds"):
            picked_guarded = sampling.finalize_step_choice(
                logits_flip,
                generated=[],
                holding=holding,
                is_last_step=False,
                rng=np.random.default_rng(0),
                greedy=True,
                temperature=1.0,
                top_p=0.95,
                kind_preserving_top_p=True,
                hold_start_bias=0.0,
                s1_hold_prior_bias=bias_hi,
                s1_hold_prior_jump_guard=guard_mode,
                enforce_validity=True,
                repetition_penalty_base=1.0,
                hold_chain_penalty=0.0,
                streak_penalty=0.0,
            )
            self.assertEqual(picked_guarded, jump_code)

    def test_s1_hold_end_bias_active_hold_gating_and_neutral_default(self) -> None:
        from stepcovnet.selection.evaluation import hold_lookahead_core

        he_probs = np.array([0.93, 0.43, 0.68], dtype=np.float32)
        held = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)
        free = np.zeros((4,), dtype=np.float32)

        # 1) Default alpha=0.0 and no active holds both yield exact 0.0 bias.
        self.assertEqual(
            sampling.compute_s1_hold_end_bias(he_probs, 0, holding=held, alpha=0.0),
            0.0,
        )
        self.assertEqual(
            sampling.compute_s1_hold_end_bias(he_probs, 0, holding=free, alpha=2.0),
            0.0,
        )
        self.assertAlmostEqual(
            sampling.compute_s1_hold_end_bias(
                he_probs, 0, holding=held, alpha=2.0, center=0.68
            ),
            2.0 * (0.93 - 0.68),
            places=5,
        )
        self.assertAlmostEqual(
            sampling.compute_s1_hold_end_bias(
                he_probs, 1, holding=held, alpha=2.0, center=0.68
            ),
            2.0 * (0.43 - 0.68),
            places=5,
        )
        # Slot gating attenuates the centered delta toward 0.0 (never flips sign).
        gated_pos = sampling.compute_s1_hold_end_bias(
            np.array([0.80], dtype=np.float32),
            0,
            holding=held,
            alpha=2.0,
            center=0.68,
            s1_slot_probs=np.array([0.30], dtype=np.float32),
            slot_gate=0.40,
            slot_gate_width=0.20,
        )
        self.assertGreater(gated_pos, 0.0)
        self.assertAlmostEqual(gated_pos, 2.0 * 0.5 * (0.80 - 0.68), places=5)
        gated_zero = sampling.compute_s1_hold_end_bias(
            np.array([0.80], dtype=np.float32),
            0,
            holding=held,
            alpha=2.0,
            center=0.68,
            s1_slot_probs=np.array([0.10], dtype=np.float32),
            slot_gate=0.40,
            slot_gate_width=0.20,
        )
        self.assertEqual(gated_zero, 0.0)
        gated_neg = sampling.compute_s1_hold_end_bias(
            np.array([0.50], dtype=np.float32),
            0,
            holding=held,
            alpha=2.0,
            center=0.68,
            s1_slot_probs=np.array([0.30], dtype=np.float32),
            slot_gate=0.40,
            slot_gate_width=0.20,
        )
        self.assertAlmostEqual(gated_neg, 2.0 * 0.5 * (0.50 - 0.68), places=5)

        # 2) score_step_logits: zero effect when holding==0 or bias==0.0.
        raw = np.linspace(-1.0, 1.0, constants.N_ARROW_CLASSES, dtype=np.float32)
        base_free = sampling.score_step_logits(
            raw,
            generated=[],
            holding=free,
            is_last_step=False,
            hold_start_bias=0.0,
            enforce_validity=True,
            repetition_penalty_base=1.0,
            hold_chain_penalty=0.0,
            streak_penalty=0.0,
            s1_hold_end_bias=0.0,
        )
        gated_free = sampling.score_step_logits(
            raw,
            generated=[],
            holding=free,
            is_last_step=False,
            hold_start_bias=0.0,
            enforce_validity=True,
            repetition_penalty_base=1.0,
            hold_chain_penalty=0.0,
            streak_penalty=0.0,
            s1_hold_end_bias=3.0,
        )
        np.testing.assert_array_equal(gated_free, base_free)

        # 3) When holding > 0, delta_he applies strictly to IS_HOLD_END_CLASS.
        base_held = sampling.score_step_logits(
            raw,
            generated=[],
            holding=held,
            is_last_step=False,
            hold_start_bias=0.0,
            enforce_validity=True,
            repetition_penalty_base=1.0,
            hold_chain_penalty=0.0,
            streak_penalty=0.0,
            s1_hold_end_bias=0.0,
        )
        delta_pos = sampling.compute_s1_hold_end_bias(
            he_probs, 0, holding=held, alpha=2.0, center=0.68
        )
        pos_held = sampling.score_step_logits(
            raw,
            generated=[],
            holding=held,
            is_last_step=False,
            hold_start_bias=0.0,
            enforce_validity=True,
            repetition_penalty_base=1.0,
            hold_chain_penalty=0.0,
            streak_penalty=0.0,
            s1_hold_end_bias=delta_pos,
        )
        legal_held = hold_state.valid_action_mask(held, is_last_step=False)
        he_legal = legal_held & constants.IS_HOLD_END_CLASS
        non_he = ~constants.IS_HOLD_END_CLASS
        np.testing.assert_allclose(
            pos_held[he_legal] - base_held[he_legal], delta_pos, atol=1e-5
        )
        np.testing.assert_array_equal(pos_held[non_he], base_held[non_he])

        # Disallowing all IS_HOLD_END_CLASS in valid_mask leaves logits untouched.
        no_he_mask = legal_held & (~constants.IS_HOLD_END_CLASS)
        masked_out = sampling.score_step_logits(
            raw,
            generated=[],
            holding=held,
            is_last_step=False,
            hold_start_bias=0.0,
            enforce_validity=True,
            repetition_penalty_base=1.0,
            hold_chain_penalty=0.0,
            streak_penalty=0.0,
            precomputed_legal_mask=no_he_mask,
            s1_hold_end_bias=delta_pos,
        )
        base_no_he = sampling.score_step_logits(
            raw,
            generated=[],
            holding=held,
            is_last_step=False,
            hold_start_bias=0.0,
            enforce_validity=True,
            repetition_penalty_base=1.0,
            hold_chain_penalty=0.0,
            streak_penalty=0.0,
            precomputed_legal_mask=no_he_mask,
            s1_hold_end_bias=0.0,
        )
        np.testing.assert_array_equal(masked_out, base_no_he)

        # 4) Lookahead decoder parity at alpha=0.0 & directional hold-release flip.
        hold_left = int(np.flatnonzero(constants.ARROW_TO_DIGITS[:, 0] == 2)[0])
        rel_left = int(
            np.flatnonzero(
                (constants.ARROW_TO_DIGITS[:, 0] == 3)
                & (constants.ARROW_TO_DIGITS[:, 1] == 0)
                & (constants.ARROW_TO_DIGITS[:, 2] == 0)
                & (constants.ARROW_TO_DIGITS[:, 3] == 0)
            )[0]
        )
        tap_right = int(
            np.flatnonzero(
                (constants.ARROW_TO_DIGITS[:, 0] == 0)
                & (constants.ARROW_TO_DIGITS[:, 1] == 0)
                & (constants.ARROW_TO_DIGITS[:, 2] == 0)
                & (constants.ARROW_TO_DIGITS[:, 3] == 1)
            )[0]
        )
        seq_logits = np.full((3, constants.N_ARROW_CLASSES), -20.0, dtype=np.float32)
        seq_logits[0, hold_left] = 5.0
        seq_logits[1, rel_left] = 2.0
        seq_logits[1, tap_right] = 2.2
        seq_logits[2, rel_left] = 5.0
        he_seq = np.array([0.99, 0.98, 0.98], dtype=np.float32)
        codes_none = hold_lookahead_core.decode_logits_constrained_hold_mbr(
            seq_logits,
            horizon=0,
            beam_width=1,
            streak_penalty=0.0,
        )
        codes_zero_a = hold_lookahead_core.decode_logits_constrained_hold_mbr(
            seq_logits,
            horizon=0,
            beam_width=1,
            streak_penalty=0.0,
            s1_hold_end_probs=he_seq,
            s1_hold_end_alpha=0.0,
            s1_hold_end_center=0.68,
        )
        np.testing.assert_array_equal(codes_zero_a, codes_none)
        self.assertEqual(int(codes_zero_a[1]), tap_right)

        codes_pos_a = hold_lookahead_core.decode_logits_constrained_hold_mbr(
            seq_logits,
            horizon=0,
            beam_width=1,
            streak_penalty=0.0,
            s1_hold_end_probs=he_seq,
            s1_hold_end_alpha=2.0,
            s1_hold_end_center=0.68,
        )
        self.assertEqual(int(codes_pos_a[1]), rel_left)


if __name__ == "__main__":
    unittest.main()
