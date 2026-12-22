from __future__ import annotations

import unittest

import numpy as np

from stepcovnet.stage2 import constants, hold_state
from stepcovnet.stage2.evaluation import sampling, sampling_batch_state


class SamplingBatchStateTest(unittest.TestCase):
    def test_public_all_exports_only(self) -> None:
        self.assertTrue(sampling_batch_state.__all__)
        self.assertTrue(
            all(not s.startswith("_") for s in sampling_batch_state.__all__)
        )
        for sym in sampling_batch_state.__all__:
            self.assertTrue(hasattr(sampling_batch_state, sym), sym)

    def test_short_hold_chain_tracker_matches_reference_and_sync(self) -> None:
        rng = np.random.default_rng(21)
        n_steps = 40
        beats = np.cumsum(
            rng.choice(np.array([0.25, 0.5, 0.75], dtype=np.float64), size=(n_steps,))
        )
        # Include rapid alternating hold starts (2 on panel 0/3) and releases (3)
        codes_pool = [0, 1, 4, 16, 64, 128, 192, 2, 3, 12, 8, 200]
        hist_codes = [
            int(codes_pool[i]) for i in rng.integers(0, len(codes_pool), size=n_steps)
        ]

        tracker = sampling_batch_state.BatchStepTracker(1)
        holding = np.zeros((constants.N_PANELS,), dtype=np.float32)
        gen: list[int] = []
        base_logits = np.zeros((constants.N_ARROW_CLASSES,), dtype=np.float32)

        for t in range(n_steps):
            ref = sampling.apply_short_hold_chain_guard(
                base_logits, gen, beats, t, holding, penalty=3.0
            )
            has_act, n_sr = tracker.short_hold_chain_counts(
                0, t_idx=t, cur_beat=float(beats[t])
            )
            actual = base_logits.copy()
            if has_act:
                actual[constants.IS_HOLD_END_CLASS & constants.IS_HOLD_START_CLASS] -= (
                    3.0 * float(1 + n_sr)
                )
            if n_sr >= 2:
                actual[constants.IS_HOLD_START_CLASS] -= 3.0 * float(n_sr - 1)
            np.testing.assert_array_equal(actual, ref)

            # Check mid-sequence resync on a second tracker starting cold at step t
            cold = sampling_batch_state.BatchStepTracker(1)
            cold.sync_row_if_needed(0, gen, holding, beats)
            c_act, c_sr = cold.short_hold_chain_counts(
                0, t_idx=t, cur_beat=float(beats[t])
            )
            self.assertEqual((c_act, c_sr), (has_act, n_sr))

            c = hist_codes[t]
            gen.append(c)
            tracker.advance_row(0, c, t, float(beats[t]))
            holding = hold_state.update_hold_state(holding, c)

    def test_short_hold_chain_tracker_multipanel_over_16_events(self) -> None:
        # 170 = 2222 (4 hold starts), 255 = 3333 (4 hold ends) on 0.05-beat steps.
        n_steps = 20
        beats = np.arange(n_steps, dtype=np.float64) * 0.05
        tracker = sampling_batch_state.BatchStepTracker(1)
        holding = np.zeros((constants.N_PANELS,), dtype=np.float32)
        gen: list[int] = []
        base_logits = np.zeros((constants.N_ARROW_CLASSES,), dtype=np.float32)
        for t in range(n_steps):
            ref = sampling.apply_short_hold_chain_guard(
                base_logits, gen, beats, t, holding, penalty=3.0
            )
            has_act, n_sr = tracker.short_hold_chain_counts(
                0, t_idx=t, cur_beat=float(beats[t])
            )
            actual = base_logits.copy()
            if has_act:
                actual[constants.IS_HOLD_END_CLASS & constants.IS_HOLD_START_CLASS] -= (
                    3.0 * float(1 + n_sr)
                )
            if n_sr >= 2:
                actual[constants.IS_HOLD_START_CLASS] -= 3.0 * float(n_sr - 1)
            np.testing.assert_array_equal(actual, ref)

            c = 170 if t % 2 == 0 else 255
            gen.append(c)
            tracker.advance_row(0, c, t, float(beats[t]))
            holding = hold_state.update_hold_state(holding, c)

    def test_update_rate_controller_fast_matches_method(self) -> None:
        rng = np.random.default_rng(99)
        with sampling.rate_control_bands_scope("cp0_hihold2"):
            rc_ref = sampling.NoteKindRateController.for_difficulty(
                "Hard", crossover_deadband=1.0, apply_note_kind=True
            )
            rc_fast = sampling.NoteKindRateController.for_difficulty(
                "Hard", crossover_deadband=1.0, apply_note_kind=True
            )
        for _ in range(100):
            code = int(rng.integers(0, constants.N_ARROW_CLASSES))
            xover = bool(rng.integers(0, 2))
            rc_ref.update(code, is_crossover=xover)
            sampling_batch_state.update_rate_controller_fast(
                rc_fast, code, is_crossover=xover
            )
            self.assertEqual(rc_fast.steps, rc_ref.steps)
            self.assertEqual(rc_fast.n_holds, rc_ref.n_holds)
            self.assertEqual(rc_fast.n_jumps, rc_ref.n_jumps)
            self.assertEqual(rc_fast.n_single_steps, rc_ref.n_single_steps)
            self.assertEqual(rc_fast.n_crossovers, rc_ref.n_crossovers)
            np.testing.assert_array_equal(rc_fast.active_holds, rc_ref.active_holds)
            np.testing.assert_array_equal(
                rc_fast.taps_while_held, rc_ref.taps_while_held
            )

    def test_resolve_batch_decoding_arrays_caches_uniform_and_per_row(self) -> None:
        tracker = sampling_batch_state.BatchStepTracker(3)
        defaults = {
            "greedy": False,
            "temperature": 0.97,
            "top_p": 0.95,
            "kind_preserving_top_p": True,
            "hold_start_bias": 0.0,
            "repetition_penalty_base": 1.04,
            "hold_chain_penalty": 3.0,
            "crossover_penalty": -1.75,
            "doublestep_penalty": 1.5,
            "s1_hold_prior_alpha": 1.0,
            "s1_hold_prior_center": 0.25,
            "s1_hold_prior_jump_guard": "none",
            "s1_hold_end_alpha": 0.0,
            "s1_hold_end_center": 0.68,
            "note_kind_temperature": 0.30,
        }
        cfg1 = sampling_batch_state.resolve_batch_decoding_arrays(
            3, tracker=tracker, row_decoding=None, defaults=defaults
        )
        cfg2 = sampling_batch_state.resolve_batch_decoding_arrays(
            3, tracker=tracker, row_decoding=None, defaults=defaults
        )
        self.assertIs(cfg1, cfg2)
        np.testing.assert_allclose(cfg1["note_kind_temperature"], [0.30, 0.30, 0.30])
        np.testing.assert_allclose(
            cfg1["streak_penalty"],
            [sampling.DEFAULT_STREAK_PENALTY] * 3,
        )

        rd = [{"greedy": True, "streak_penalty": 0.0}, None, {"temperature": 0.8}]
        cfg3 = sampling_batch_state.resolve_batch_decoding_arrays(
            3, tracker=tracker, row_decoding=rd, defaults=defaults
        )
        self.assertEqual(cfg3["greedy"].tolist(), [True, False, False])
        np.testing.assert_allclose(cfg3["temperature"], [0.97, 0.97, 0.8])
        np.testing.assert_allclose(
            cfg3["streak_penalty"],
            [0.0, sampling.DEFAULT_STREAK_PENALTY, sampling.DEFAULT_STREAK_PENALTY],
        )

    def test_tracker_and_rate_controller_oob_and_overflow_edges(self) -> None:
        # sync_row_if_needed with beats=None, out-of-range token (146->154, 158->170)
        tr = sampling_batch_state.BatchStepTracker(1)
        tr.sync_row_if_needed(0, [999], np.zeros(4, dtype=np.float32), None)
        self.assertEqual(int(tr.streak_panel[0]), -1)
        # advance_row with out-of-range code (217-218)
        tr.advance_row(0, 999, 1, 0.5)
        self.assertEqual(int(tr.streak_len[0]), 0)
        # _record_hold_step short_end_events > max_events truncation (line 191)
        beats_long = np.arange(80, dtype=np.float64) * 0.01
        for i in range(40):
            tr.advance_row(0, 170, 2 * i, float(beats_long[2 * i]))
            tr.advance_row(0, 255, 2 * i + 1, float(beats_long[2 * i + 1]))
        self.assertLessEqual(len(tr.short_end_events[0]), 4 * 24)
        # panel_recency_features_batched with no active panels (line 289)
        rec = sampling_batch_state.panel_recency_features_batched(
            np.zeros((2, 4)), np.zeros((2, 4), dtype=bool), np.zeros(2)
        )
        np.testing.assert_array_equal(rec, 1.0)
        # update_rate_controller_fast with out-of-range code (301->exit)
        rc = sampling.NoteKindRateController(
            hold_min=0.0, hold_max=1.0, jump_min=0.0, jump_max=1.0
        )
        sampling_batch_state.update_rate_controller_fast(rc, 999, is_crossover=False)
        self.assertEqual(rc.steps, 1)


if __name__ == "__main__":
    unittest.main()
