from __future__ import annotations

import math
import unittest

import numpy as np
import torch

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
        left_tap = 64  # panel 0 ("1000")
        down_tap = 16  # panel 1 ("0100")
        jump = 80  # jump ("1100")
        logits = np.zeros(constants.N_ARROW_CLASSES, dtype=np.float32)

        # Streak < soft_start (7) leaves 2-6 note jacks completely untouched.
        out_short = sampling.apply_same_panel_streak_guard(logits, [left_tap] * 6)
        self.assertIs(out_short, logits)

        # Disabled when penalty <= 0.
        out_off = sampling.apply_same_panel_streak_guard(
            logits, [left_tap] * 12, penalty=0.0
        )
        self.assertIs(out_off, logits)

        # Soft escalating penalty for streak 7..9 strictly on left_tap panel.
        out_s7 = sampling.apply_same_panel_streak_guard(logits, [left_tap] * 7)
        self.assertAlmostEqual(float(out_s7[left_tap]), -1.5, places=5)
        self.assertAlmostEqual(float(out_s7[down_tap]), 0.0, places=5)
        self.assertAlmostEqual(float(out_s7[jump]), 0.0, places=5)

        out_s9 = sampling.apply_same_panel_streak_guard(logits, [left_tap] * 9)
        self.assertAlmostEqual(float(out_s9[left_tap]), -4.5, places=5)

        # Hard cap at 10 breaks confident p=0.999 same-panel streak via finalize_step_choice.
        conf_logits = np.full(constants.N_ARROW_CLASSES, -8.0, dtype=np.float32)
        conf_logits[left_tap] = float(math.log(0.999))
        conf_logits[down_tap] = -3.0
        holding = np.zeros(constants.N_PANELS, dtype=bool)
        picked = sampling.finalize_step_choice(
            conf_logits,
            generated=[left_tap] * 10,
            holding=holding,
            is_last_step=False,
            rng=np.random.default_rng(0),
            greedy=True,
            temperature=1.0,
            top_p=0.9,
            kind_preserving_top_p=True,
            hold_start_bias=0.0,
            enforce_validity=True,
            repetition_penalty_base=1.0,
        )
        self.assertEqual(picked, down_tap)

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


if __name__ == "__main__":
    unittest.main()
