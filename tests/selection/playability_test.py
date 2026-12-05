from __future__ import annotations

import importlib.util
import unittest

import numpy as np

from stepcovnet.selection import constants as sel_constants
from stepcovnet.selection import playability


def _code(left: int = 0, down: int = 0, up: int = 0, right: int = 0) -> int:
    return left * 64 + down * 16 + up * 4 + right


class PlayabilityTest(unittest.TestCase):
    def test_clean_alternation_crossover_and_candle(self) -> None:
        # L -> D -> R -> U -> L:
        # - L(0), D(1), R(3) is a candle (0, 1, 3) and lands L on R (crossover).
        # - R(3), U(2), L(0) is a second candle (3, 2, 0) recovering cleanly.
        codes = [
            _code(left=1),
            _code(down=1),
            _code(right=1),
            _code(up=1),
            _code(left=1),
        ]
        beats = [0.0, 0.25, 0.5, 0.75, 1.0]
        res = playability.analyze_choreography(codes, beats=beats)
        self.assertEqual(res["n_steps"], 5)
        self.assertEqual(res["n_doublesteps"], 0)
        self.assertEqual(res["doublestep_rate"], 0.0)
        self.assertEqual(res["n_candles"], 2)
        self.assertAlmostEqual(float(res["candle_rate"]), 2.0 / 3.0)
        self.assertEqual(res["n_crossovers"], 2)  # step 2 (L on R) + step 3 (R on U)
        self.assertAlmostEqual(float(res["crossover_rate"]), 2.0 / 5.0)
        self.assertEqual(res["n_footswitches"], 0)
        self.assertEqual(res["n_jacks"], 0)

    def test_hold_forced_doublestep_and_hand(self) -> None:
        # Step 0: Hold Left(0) -> L pinned
        # Step 1: Tap Down(1) -> R steps
        # Step 2: Tap Up(2) -> R must doublestep because L is holding Left(0)
        # Step 3: Jump Down+Up while still holding Left(0) -> Jump + Hand!
        # Step 4: Release Left(0)
        codes = [
            _code(left=2),
            _code(down=1),
            _code(up=1),
            _code(down=1, up=1),
            _code(left=3),
        ]
        beats = [0.0, 0.5, 1.0, 1.5, 2.0]
        times = [0.0, 0.25, 0.5, 0.75, 1.0]
        res = playability.analyze_choreography(codes, beats=beats, times=times)
        self.assertEqual(res["n_doublesteps"], 1)
        self.assertAlmostEqual(float(res["doublestep_rate"]), 0.5)
        self.assertEqual(res["n_jumps"], 1)
        self.assertEqual(res["n_hands"], 1)
        self.assertAlmostEqual(float(res["jump_rate"]), 1.0 / 5.0)
        self.assertAlmostEqual(float(res["hand_rate"]), 1.0 / 5.0)

    def test_footswitch_vs_jack_timing_and_panel_rules(self) -> None:
        # Center panel Down->Down at 0.5 beats = footswitch (L -> R -> L -> R).
        footswitch_codes = [
            _code(left=1),
            _code(down=1),
            _code(down=1),
            _code(right=1),
        ]
        fs_res = playability.analyze_choreography(
            footswitch_codes, beats=[0.0, 0.5, 1.0, 1.5]
        )
        self.assertEqual(fs_res["n_footswitches"], 1)
        self.assertEqual(fs_res["n_jacks"], 0)
        self.assertEqual(fs_res["n_doublesteps"], 0)

        # Outer panel Left->Left and fast center 16th repeat -> jacks.
        jack_codes = [
            _code(left=1),
            _code(left=1),
            _code(down=1),
            _code(down=1),
        ]
        jack_res = playability.analyze_choreography(
            jack_codes, beats=[0.0, 0.5, 1.0, 1.25]
        )
        self.assertEqual(jack_res["n_jacks"], 2)
        self.assertEqual(jack_res["n_footswitches"], 0)

        # Times-only fast repeat on center panel also registers as jack.
        times_jack = playability.analyze_choreography(
            [_code(down=1), _code(down=1)], times=[0.0, 0.10]
        )
        self.assertEqual(times_jack["n_jacks"], 1)

        # No timing provided -> center repeat defaults to footswitch, outer repeat to jack.
        untimed_fs = playability.analyze_choreography([_code(up=1), _code(up=1)])
        self.assertEqual(untimed_fs["n_footswitches"], 1)
        untimed_outer = playability.analyze_choreography([_code(left=1), _code(left=1)])
        self.assertEqual(untimed_outer["n_jacks"], 1)
        self.assertEqual(untimed_outer["n_slow_repeats"], 0)

    def test_slow_outer_panel_repeats_excluded_from_jacks(self) -> None:
        # Quarter-note Left->Left and Right->Right repeats (1.0 beat apart) stay
        # on the same foot naturally, so they are slow repeats rather than jacks.
        slow_codes = [
            _code(left=1),
            _code(left=1),
            _code(right=1),
            _code(right=1),
        ]
        slow_res = playability.analyze_choreography(
            slow_codes, beats=[0.0, 1.0, 2.0, 3.0]
        )
        self.assertEqual(slow_res["n_jacks"], 0)
        self.assertEqual(slow_res["jack_rate"], 0.0)
        self.assertEqual(slow_res["n_slow_repeats"], 2)
        self.assertAlmostEqual(float(slow_res["slow_repeat_rate"]), 2.0 / 3.0)
        self.assertEqual(slow_res["n_doublesteps"], 0)
        self.assertEqual(slow_res["n_footswitches"], 0)

        # Fast outer repeats (0.5 beat on Left, 0.25 beat on Right) still count as jacks.
        fast_res = playability.analyze_choreography(
            slow_codes, beats=[0.0, 0.5, 1.5, 1.75]
        )
        self.assertEqual(fast_res["n_jacks"], 2)
        self.assertEqual(fast_res["n_slow_repeats"], 0)

        # Times-only fallback: 0.5s outer repeat is slow; 0.25s outer repeat is a jack.
        slow_sec = playability.analyze_choreography(
            [_code(left=1), _code(left=1)], times=[0.0, 0.5]
        )
        self.assertEqual(slow_sec["n_jacks"], 0)
        self.assertEqual(slow_sec["n_slow_repeats"], 1)

        fast_sec = playability.analyze_choreography(
            [_code(right=1), _code(right=1)], times=[0.0, 0.25]
        )
        self.assertEqual(fast_sec["n_jacks"], 1)
        self.assertEqual(fast_sec["n_slow_repeats"], 0)

    def test_hold_duration_distribution_and_edge_cases(self) -> None:
        codes = [
            _code(left=2),  # start hold 1 at beat 0.0 / t=0.0
            _code(right=1),
            _code(left=3, down=2),  # end hold 1 at beat 1.0 / t=0.5; start hold 2
            _code(down=3),  # end hold 2 at beat 3.5 / t=1.75
            _code(up=2),  # unterminated hold
            _code(right=3),  # unmatched release
        ]
        beats = [0.0, 0.5, 1.0, 3.5, 4.0, 4.5]
        times = [0.0, 0.25, 0.5, 1.75, 2.0, 2.25]
        dist = playability.compute_hold_duration_distribution(
            codes, beats=beats, times=times
        )
        self.assertEqual(dist["n_completed_holds"], 2)
        self.assertEqual(dist["n_unterminated_holds"], 1)
        self.assertEqual(dist["n_unmatched_releases"], 1)
        self.assertEqual(dist["steps"]["min"], 1.0)
        self.assertEqual(dist["steps"]["max"], 2.0)
        self.assertAlmostEqual(dist["beats"]["mean"], 1.75)
        self.assertEqual(dist["beats"]["buckets"]["0.5-1.0"], 1)
        self.assertEqual(dist["beats"]["buckets"]["2.0-4.0"], 1)
        self.assertAlmostEqual(dist["seconds"]["min"], 0.5)
        self.assertAlmostEqual(dist["seconds"]["max"], 1.25)

    def test_confusion_counts_and_combined_analyze_playability(self) -> None:
        gt = [
            _code(left=2),  # hold_start, single
            _code(down=1),  # tap, single
            _code(left=1, right=1),  # tap, jump
            _code(left=3),  # other (release), other
        ]
        pred = [
            _code(left=1),  # hold_start -> tap confusion; single -> single
            _code(down=2),  # tap -> hold_start confusion; single -> single
            _code(left=1),  # jump -> single confusion; tap -> tap
            _code(left=1, right=1),  # other -> jump confusion; other -> tap
        ]
        report = playability.analyze_playability(
            pred, gt, beats=[0.0, 0.5, 1.0, 1.5], times=[0.0, 0.25, 0.5, 0.75]
        )
        conf = report["confusion"]
        self.assertEqual(conf["n_steps"], 4)
        self.assertEqual(conf["exact_match"], 0)
        hs = conf["hold_start_vs_tap"]
        self.assertEqual(hs["gt_hold_start_pred_tap"], 1)
        self.assertEqual(hs["gt_tap_pred_hold_start"], 1)
        self.assertEqual(hs["gt_tap_pred_tap"], 1)
        self.assertEqual(hs["gt_other_pred_tap"], 1)

        js = conf["jump_vs_single"]
        self.assertEqual(js["gt_single_pred_single"], 2)
        self.assertEqual(js["gt_jump_pred_single"], 1)
        self.assertEqual(js["gt_other_pred_jump"], 1)

    def test_empty_and_validation_errors(self) -> None:
        empty = playability.analyze_choreography([])
        self.assertEqual(empty["n_steps"], 0)
        self.assertEqual(empty["doublestep_rate"], 0.0)
        self.assertEqual(empty["n_slow_repeats"], 0)
        self.assertEqual(empty["slow_repeat_rate"], 0.0)
        empty_holds = playability.compute_hold_duration_distribution([])
        self.assertEqual(empty_holds["steps"]["count"], 0)

        with self.assertRaises(ValueError):
            playability.analyze_choreography([256])

    @unittest.skipUnless(
        importlib.util.find_spec("torch") is not None,
        "torch required for stepcovnet.selection.evaluation",
    )
    def test_kind_preserving_top_p_retains_hold_start_tail_and_respects_masks(
        self,
    ) -> None:
        from stepcovnet.selection import evaluation

        logits = np.full((sel_constants.N_ARROW_CLASSES,), -1e9, dtype=np.float32)
        tap_codes = [64, 16, 4, 1]
        hold_codes = [128, 32, 8, 2]
        for code in tap_codes:
            logits[code] = float(np.log(0.225))
        for code in hold_codes:
            logits[code] = float(np.log(0.025))
        legal_set = set(tap_codes) | set(hold_codes)

        rng_flat = np.random.default_rng(0)
        flat_draws = [
            evaluation._sample_from_logits(
                logits,
                rng_flat,
                greedy=False,
                temperature=1.0,
                top_p=0.9,
                kind_preserving_top_p=False,
            )
            for _ in range(2000)
        ]
        self.assertTrue(all(c in legal_set for c in flat_draws))
        self.assertEqual(
            sum(1 for c in flat_draws if sel_constants.IS_HOLD_START_CLASS[c]), 0
        )

        rng_kind = np.random.default_rng(0)
        kind_draws = [
            evaluation._sample_from_logits(
                logits,
                rng_kind,
                greedy=False,
                temperature=1.0,
                top_p=0.9,
                kind_preserving_top_p=True,
            )
            for _ in range(2000)
        ]
        self.assertTrue(all(c in legal_set for c in kind_draws))
        hs_frac = sum(
            1 for c in kind_draws if sel_constants.IS_HOLD_START_CLASS[c]
        ) / len(kind_draws)
        self.assertGreaterEqual(hs_frac, 0.06)
        self.assertLessEqual(hs_frac, 0.14)

    @unittest.skipUnless(
        importlib.util.find_spec("torch") is not None,
        "torch required for stepcovnet.selection.evaluation",
    )
    def test_hold_start_bias_emits_holds_with_zero_validity_violations(self) -> None:
        import torch

        from stepcovnet import metrics
        from stepcovnet.selection import config as sel_config
        from stepcovnet.selection import datasets as sel_datasets
        from stepcovnet.selection import evaluation

        class _DummyDdcModel(torch.nn.Module):
            def forward(self, prev_t, aux_t, hidden=None):  # noqa: ARG002
                logits = torch.zeros(
                    (prev_t.shape[0], prev_t.shape[1], sel_constants.N_ARROW_CLASSES),
                    dtype=torch.float32,
                    device=prev_t.device,
                )
                return {"logits": logits, "hidden": None}

        n_steps = 40
        times = np.arange(n_steps, dtype=np.float64) * 0.5
        beats = np.arange(n_steps, dtype=np.float64)
        chart = sel_datasets.SelectionChart(
            song_key="dummy",
            difficulty="challenge",
            meter=10,
            bpm=120.0,
            density=1.0,
            times_sec=times,
            beats=beats,
            arrow_codes=np.zeros((n_steps,), dtype=np.int64),
            delta_beat_prev=np.ones((n_steps,), dtype=np.float32),
            delta_beat_next=np.ones((n_steps,), dtype=np.float32),
            beat_phase=np.zeros((n_steps,), dtype=np.float32),
            hold_states=np.zeros((n_steps, sel_constants.N_PANELS), dtype=np.float32),
            audio_path="",
            panel_recency=np.ones((n_steps, sel_constants.N_PANELS), dtype=np.float32),
        )
        exp = sel_config.SelectionExperimentConfig(
            dataset=sel_config.SelectionDatasetConfig(
                training_index_path="unused",
                audio_feature_type=sel_constants.AUDIO_TYPE_NONE,
                use_hold_state_input=True,
                use_panel_recency_input=True,
                use_difficulty_input=True,
                use_density_input=True,
            ),
            model=sel_config.SelectionModelConfig(
                model_type=sel_constants.MODEL_TYPE_DDC
            ),
            run=sel_config.SelectionRunConfig(),
        )
        codes = evaluation.generate_chart_autoregressive(
            _DummyDdcModel(),
            chart,
            exp,
            device=torch.device("cpu"),
            greedy=False,
            temperature=1.0,
            top_p=0.9,
            kind_preserving_top_p=True,
            hold_start_bias=5.0,
            enforce_validity=True,
            seed=7,
        )
        hold_starts = int(np.sum(sel_constants.ARROW_TO_DIGITS[codes] == 2))
        violations, hold_ends, _ = metrics.compute_chart_validity_violations(codes)
        self.assertGreater(hold_starts, 0)
        self.assertEqual(hold_starts, hold_ends)
        self.assertEqual(violations, 0)
        with self.assertRaises(ValueError):
            playability.analyze_choreography([1, 2], beats=[0.0])
        with self.assertRaises(ValueError):
            playability.compute_note_confusion([1], [1, 2])

    @unittest.skipUnless(
        importlib.util.find_spec("torch") is not None,
        "torch required for stepcovnet.selection.evaluation",
    )
    def test_short_hold_chain_guard_blocks_mini_hold_loops_and_preserves_normal_holds(
        self,
    ) -> None:
        import torch

        from stepcovnet import metrics
        from stepcovnet.selection import config as sel_config
        from stepcovnet.selection import datasets as sel_datasets
        from stepcovnet.selection import evaluation

        base = np.zeros((sel_constants.N_ARROW_CLASSES,), dtype=np.float32)
        penalty = 3.0

        # 1. Active <=0.5b hold penalizes immediate hold-release+hold-start handoffs
        # while leaving clean hold releases intact.
        out_handoff = evaluation._apply_short_hold_chain_guard(
            base,
            generated=[_code(up=2)],
            beats=np.array([0.0, 0.5], dtype=np.float64),
            t_idx=1,
            holding=np.array([0.0, 0.0, 1.0, 0.0], dtype=np.float32),
            penalty=penalty,
        )
        self.assertAlmostEqual(
            float(out_handoff[_code(up=3, right=2)] - base[_code(up=3, right=2)]),
            -penalty,
        )
        self.assertAlmostEqual(
            float(out_handoff[_code(up=3, right=1)] - base[_code(up=3, right=1)]),
            0.0,
        )
        self.assertAlmostEqual(
            float(out_handoff[_code(up=3)] - base[_code(up=3)]),
            0.0,
        )

        # 2. Normal >=1.0b hold leaves all 256 logits completely unchanged.
        out_normal_active = evaluation._apply_short_hold_chain_guard(
            base,
            generated=[_code(up=2)],
            beats=np.array([0.0, 1.0], dtype=np.float64),
            t_idx=1,
            holding=np.array([0.0, 0.0, 1.0, 0.0], dtype=np.float32),
            penalty=penalty,
        )
        np.testing.assert_array_equal(out_normal_active, base)
        out_normal_done = evaluation._apply_short_hold_chain_guard(
            base,
            generated=[_code(up=2), _code(up=3)],
            beats=np.array([0.0, 1.0, 1.5], dtype=np.float64),
            t_idx=2,
            holding=np.zeros((sel_constants.N_PANELS,), dtype=np.float32),
            penalty=penalty,
        )
        np.testing.assert_array_equal(out_normal_done, base)

        # 3. Escalating penalty across 3 consecutive <=0.5b holds damps all hold-starts.
        chain_gen = [
            _code(up=2),
            _code(up=3, right=2),
            _code(down=2, right=3),
            _code(down=3),
        ]
        out_chain = evaluation._apply_short_hold_chain_guard(
            base,
            generated=chain_gen,
            beats=np.array([0.0, 0.5, 1.0, 1.5, 2.0], dtype=np.float64),
            t_idx=4,
            holding=np.zeros((sel_constants.N_PANELS,), dtype=np.float32),
            penalty=penalty,
        )
        self.assertAlmostEqual(
            float(out_chain[_code(left=2)] - base[_code(left=2)]),
            -3.0 * penalty,
        )
        self.assertAlmostEqual(
            float(out_chain[_code(left=1)] - base[_code(left=1)]),
            0.0,
        )

        # 4. Penalty <= 0 disables guard completely.
        out_disabled = evaluation._apply_short_hold_chain_guard(
            base,
            generated=[_code(up=2)],
            beats=np.array([0.0, 0.5], dtype=np.float64),
            t_idx=1,
            holding=np.array([0.0, 0.0, 1.0, 0.0], dtype=np.float32),
            penalty=0.0,
        )
        np.testing.assert_array_equal(out_disabled, base)

        # 5. End-to-end greedy decoding breaks a synthetic 0.5b mini-hold loop.
        class _MiniHoldLoopDdcModel(torch.nn.Module):
            def forward(self, prev_t, aux_t, hidden=None):  # noqa: ARG002
                logits = torch.full(
                    (prev_t.shape[0], prev_t.shape[1], sel_constants.N_ARROW_CLASSES),
                    -10.0,
                    dtype=torch.float32,
                    device=prev_t.device,
                )
                # Strongly prefer a cyclic 0.5b Up<->Down hold handoff if unguarded,
                # with initial up=2 (1.5) above left=1 (1.0) so handoffs beat both.
                logits[:, :, _code(up=2)] = 1.5
                logits[:, :, _code(up=3, down=2)] = 2.0
                logits[:, :, _code(down=3, up=2)] = 2.0
                logits[:, :, _code(up=3)] = 0.5
                logits[:, :, _code(down=3)] = 0.5
                logits[:, :, _code(left=1)] = 1.0
                return {"logits": logits, "hidden": None}

        n_steps = 16
        beats_half = np.arange(n_steps, dtype=np.float64) * 0.5
        chart = sel_datasets.SelectionChart(
            song_key="hold_loop",
            difficulty="hard",
            meter=9,
            bpm=120.0,
            density=2.0,
            times_sec=beats_half * 0.5,
            beats=beats_half,
            arrow_codes=np.zeros((n_steps,), dtype=np.int64),
            delta_beat_prev=np.full((n_steps,), 0.5, dtype=np.float32),
            delta_beat_next=np.full((n_steps,), 0.5, dtype=np.float32),
            beat_phase=np.mod(beats_half, 1.0).astype(np.float32),
            hold_states=np.zeros((n_steps, sel_constants.N_PANELS), dtype=np.float32),
            audio_path="",
            panel_recency=np.ones((n_steps, sel_constants.N_PANELS), dtype=np.float32),
        )
        exp = sel_config.SelectionExperimentConfig(
            dataset=sel_config.SelectionDatasetConfig(
                training_index_path="unused",
                audio_feature_type=sel_constants.AUDIO_TYPE_NONE,
                use_hold_state_input=True,
                use_panel_recency_input=True,
                use_difficulty_input=True,
                use_density_input=True,
            ),
            model=sel_config.SelectionModelConfig(
                model_type=sel_constants.MODEL_TYPE_DDC
            ),
            run=sel_config.SelectionRunConfig(),
        )
        mdl = _MiniHoldLoopDdcModel()
        unguarded = evaluation.generate_chart_autoregressive(
            mdl,
            chart,
            exp,
            device=torch.device("cpu"),
            greedy=True,
            enforce_validity=True,
            hold_chain_penalty=0.0,
        )
        guarded = evaluation.generate_chart_autoregressive(
            mdl,
            chart,
            exp,
            device=torch.device("cpu"),
            greedy=True,
            enforce_validity=True,
            hold_chain_penalty=evaluation.DEFAULT_HOLD_CHAIN_PENALTY,
        )
        unguarded_hs = int(np.sum(sel_constants.ARROW_TO_DIGITS[unguarded] == 2))
        guarded_hs = int(np.sum(sel_constants.ARROW_TO_DIGITS[guarded] == 2))
        unguarded_dur = playability.compute_hold_duration_distribution(
            unguarded, beats=beats_half
        )
        guarded_dur = playability.compute_hold_duration_distribution(
            guarded, beats=beats_half
        )
        viol_g, _, _ = metrics.compute_chart_validity_violations(guarded)
        self.assertEqual(viol_g, 0)
        self.assertGreaterEqual(unguarded_hs, 10)
        self.assertGreaterEqual(int(unguarded_dur["beats"]["buckets"]["<=0.5"]), 10)
        self.assertLess(guarded_hs, unguarded_hs)
        self.assertEqual(int(guarded_dur["beats"]["buckets"]["<=0.5"]), 0)

    @unittest.skipUnless(
        importlib.util.find_spec("torch") is not None,
        "torch required for stepcovnet.selection.evaluation",
    )
    def test_kind_preserving_top_p_keeps_unsharpened_kind_marginals_under_low_temperature(
        self,
    ) -> None:
        from stepcovnet.selection import evaluation

        logits = np.full((sel_constants.N_ARROW_CLASSES,), -1e9, dtype=np.float32)
        tap_codes = [64, 16, 4, 1]
        hold_codes = [128, 32, 8, 2]
        for code in tap_codes:
            logits[code] = float(np.log(0.225))
        for code in hold_codes:
            logits[code] = float(np.log(0.025))

        rng = np.random.default_rng(17)
        draws = [
            evaluation._sample_from_logits(
                logits,
                rng,
                greedy=False,
                temperature=0.5,
                top_p=0.9,
                kind_preserving_top_p=True,
            )
            for _ in range(3000)
        ]
        hs_frac = sum(1 for c in draws if sel_constants.IS_HOLD_START_CLASS[c]) / len(
            draws
        )
        # Under T=0.5 flattening without unsharpened kind marginals, hold_start ~1.3%.
        # With unsharpened T=1.0 kind marginals, hold_start remains ~10%.
        self.assertGreaterEqual(hs_frac, 0.07)
        self.assertLessEqual(hs_frac, 0.13)

    @unittest.skipUnless(
        importlib.util.find_spec("torch") is not None,
        "torch required for stepcovnet.selection.evaluation",
    )
    def test_note_kind_rate_controller_prevents_zero_hold_collapse_and_respects_guards(
        self,
    ) -> None:
        import torch

        from stepcovnet import metrics
        from stepcovnet.selection import config as sel_config
        from stepcovnet.selection import datasets as sel_datasets
        from stepcovnet.selection import evaluation

        raw = np.zeros((sel_constants.N_ARROW_CLASSES,), dtype=np.float32)
        beg_ctrl = evaluation._NoteKindRateController.for_difficulty("beginner")
        beg_out = beg_ctrl.apply(
            raw,
            holding=np.zeros((sel_constants.N_PANELS,), dtype=np.float32),
            delta_beat_next=1.0,
        )
        self.assertTrue(np.allclose(beg_out[sel_constants.IS_HOLD_START_CLASS], 0.0))

        med_ctrl = evaluation._NoteKindRateController.for_difficulty("medium")
        pure_jumps = sel_constants.IS_JUMP_CLASS & ~sel_constants.IS_HOLD_START_CLASS
        single_holds = (
            sel_constants.IS_HOLD_START_CLASS
            & ~sel_constants.IS_JUMP_CLASS
            & ~sel_constants.IS_HOLD_END_CLASS
        )
        hold_jumps = sel_constants.IS_HOLD_START_CLASS & sel_constants.IS_JUMP_CLASS
        # Guard blocks positive hold boost when gap < 0.75 beats or hold active.
        short_out = med_ctrl.apply(
            raw,
            holding=np.zeros((sel_constants.N_PANELS,), dtype=np.float32),
            delta_beat_next=0.5,
        )
        self.assertTrue(np.allclose(short_out[sel_constants.IS_HOLD_START_CLASS], 0.0))
        active_h = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)
        held_out = med_ctrl.apply(raw, holding=active_h, delta_beat_next=1.0)
        self.assertTrue(np.allclose(held_out[sel_constants.IS_HOLD_START_CLASS], 0.0))
        # Candidate filter blocks boosting when P_raw(hold_start) < 0.005.
        no_sustain = np.full((sel_constants.N_ARROW_CLASSES,), -12.0, dtype=np.float32)
        for tap in (64, 16, 4, 1):
            no_sustain[tap] = 4.0
        filtered_out = med_ctrl.apply(
            no_sustain,
            holding=np.zeros((sel_constants.N_PANELS,), dtype=np.float32),
            delta_beat_next=1.0,
        )
        self.assertTrue(
            np.allclose(
                filtered_out[sel_constants.IS_HOLD_START_CLASS],
                no_sustain[sel_constants.IS_HOLD_START_CLASS],
            )
        )
        # Normal >=0.75 gap boosts single-holds & pure jumps only (never hold-jumps).
        boosted = med_ctrl.apply(
            raw,
            holding=np.zeros((sel_constants.N_PANELS,), dtype=np.float32),
            delta_beat_next=1.0,
        )
        self.assertGreater(float(boosted[single_holds][0]), 0.5)
        self.assertTrue(np.allclose(boosted[hold_jumps], 0.0))
        self.assertGreater(float(boosted[pure_jumps][0]), 0.5)
        # Deadband neutrality: inside [hold_min, hold_max] & [jump_min, jump_max], returns logits unchanged.
        med_ctrl.steps = 75
        med_ctrl.n_holds = 5
        med_ctrl.n_jumps = 4
        neutral = med_ctrl.apply(
            raw,
            holding=np.zeros((sel_constants.N_PANELS,), dtype=np.float32),
            delta_beat_next=1.0,
        )
        self.assertTrue(np.allclose(neutral, 0.0))
        # Negative damping applies if holds/jumps exceed ceiling.
        med_ctrl.steps = 20
        med_ctrl.n_holds = 10
        med_ctrl.n_jumps = 10
        damped = med_ctrl.apply(
            raw,
            holding=np.zeros((sel_constants.N_PANELS,), dtype=np.float32),
            delta_beat_next=1.0,
        )
        self.assertLess(float(damped[sel_constants.IS_HOLD_START_CLASS][0]), -0.5)
        self.assertLess(float(damped[pure_jumps][0]), -0.5)

        class _TapBiasedDdcModel(torch.nn.Module):
            def forward(self, prev_t, aux_t, hidden=None, **_kwargs):  # noqa: ARG002
                logits = torch.full(
                    (prev_t.shape[0], prev_t.shape[1], sel_constants.N_ARROW_CLASSES),
                    -10.0,
                    dtype=torch.float32,
                    device=prev_t.device,
                )
                for tap in (64, 16, 4, 1):
                    logits[..., tap] = 3.0
                for hold_s in (128, 32, 8, 2):
                    logits[..., hold_s] = -2.0
                for hold_e in (192, 48, 12, 3):
                    logits[..., hold_e] = 0.0
                for jmp in (80, 68, 65, 20, 17, 5):
                    logits[..., jmp] = -2.0
                return {"logits": logits, "hidden": None}

        n_steps = 120
        times = np.arange(n_steps, dtype=np.float64) * 0.5
        beats = np.arange(n_steps, dtype=np.float64)
        chart = sel_datasets.SelectionChart(
            song_key="dummy_tap_bias",
            difficulty="medium",
            meter=6,
            bpm=120.0,
            density=1.0,
            times_sec=times,
            beats=beats,
            arrow_codes=np.zeros((n_steps,), dtype=np.int64),
            delta_beat_prev=np.ones((n_steps,), dtype=np.float32),
            delta_beat_next=np.ones((n_steps,), dtype=np.float32),
            beat_phase=np.zeros((n_steps,), dtype=np.float32),
            hold_states=np.zeros((n_steps, sel_constants.N_PANELS), dtype=np.float32),
            audio_path="",
            panel_recency=np.ones((n_steps, sel_constants.N_PANELS), dtype=np.float32),
        )
        exp = sel_config.SelectionExperimentConfig(
            dataset=sel_config.SelectionDatasetConfig(
                training_index_path="unused",
                audio_feature_type=sel_constants.AUDIO_TYPE_NONE,
                use_hold_state_input=True,
                use_panel_recency_input=True,
                use_difficulty_input=True,
                use_density_input=True,
            ),
            model=sel_config.SelectionModelConfig(
                model_type=sel_constants.MODEL_TYPE_DDC
            ),
            run=sel_config.SelectionRunConfig(),
        )
        mdl = _TapBiasedDdcModel()
        uncontrolled = evaluation.generate_chart_autoregressive(
            mdl,
            chart,
            exp,
            device=torch.device("cpu"),
            greedy=False,
            temperature=1.0,
            top_p=0.95,
            kind_preserving_top_p=True,
            enforce_validity=True,
            seed=2,
        )
        controlled_solo = evaluation.generate_chart_autoregressive(
            mdl,
            chart,
            exp,
            device=torch.device("cpu"),
            greedy=False,
            temperature=1.0,
            top_p=0.95,
            kind_preserving_top_p=True,
            enforce_validity=True,
            note_kind_rate_control=True,
            seed=2,
        )
        controlled_ens = evaluation.generate_chart_ensemble_autoregressive(
            [(mdl, exp)],
            [chart],
            [1.0],
            device=torch.device("cpu"),
            greedy=False,
            temperature=1.0,
            top_p=0.95,
            kind_preserving_top_p=True,
            enforce_validity=True,
            note_kind_rate_control=True,
            seed=2,
        )
        h_unctrl = int(np.sum(sel_constants.IS_HOLD_START_CLASS[uncontrolled]))
        h_solo = int(np.sum(sel_constants.IS_HOLD_START_CLASS[controlled_solo]))
        j_solo = int(np.sum(sel_constants.IS_JUMP_CLASS[controlled_solo]))
        h_ens = int(np.sum(sel_constants.IS_HOLD_START_CLASS[controlled_ens]))
        j_ens = int(np.sum(sel_constants.IS_JUMP_CLASS[controlled_ens]))
        self.assertGreater(h_solo, h_unctrl)
        self.assertGreater(h_ens, h_unctrl)
        self.assertGreater(j_solo, 0)
        self.assertGreater(j_ens, 0)
        self.assertEqual(
            metrics.compute_chart_validity_violations(controlled_solo)[0], 0
        )
        self.assertEqual(
            metrics.compute_chart_validity_violations(controlled_ens)[0], 0
        )

    @unittest.skipUnless(
        importlib.util.find_spec("torch") is not None,
        "torch required for stepcovnet.selection.evaluation",
    )
    def test_active_hold_release_guard_caps_taps_while_held(self) -> None:
        import torch

        from stepcovnet import metrics
        from stepcovnet.selection import config as sel_config
        from stepcovnet.selection import datasets as sel_datasets
        from stepcovnet.selection import evaluation

        class _OverHoldDdcModel(torch.nn.Module):
            def forward(self, prev_t, aux_t, hidden=None, **_kwargs):  # noqa: ARG002
                logits = torch.full(
                    (prev_t.shape[0], prev_t.shape[1], sel_constants.N_ARROW_CLASSES),
                    -8.0,
                    dtype=torch.float32,
                    device=prev_t.device,
                )
                # Always prefers hold start (0002) at step 0, then endless D taps (16=0100) while holding R!
                logits[..., 2] = 6.0
                logits[..., 16] = 4.0
                logits[..., 3] = 0.0
                logits[..., 19] = 0.0  # 0103 (step D + release R)
                return {"logits": logits, "hidden": None}

        n_steps = 24
        times = np.arange(n_steps, dtype=np.float64) * 0.5
        beats = np.arange(n_steps, dtype=np.float64)
        chart = sel_datasets.SelectionChart(
            song_key="dummy_overhold",
            difficulty="medium",
            meter=6,
            bpm=120.0,
            density=1.0,
            times_sec=times,
            beats=beats,
            arrow_codes=np.zeros((n_steps,), dtype=np.int64),
            delta_beat_prev=np.ones((n_steps,), dtype=np.float32),
            delta_beat_next=np.ones((n_steps,), dtype=np.float32),
            beat_phase=np.zeros((n_steps,), dtype=np.float32),
            hold_states=np.zeros((n_steps, sel_constants.N_PANELS), dtype=np.float32),
            audio_path="",
            panel_recency=np.ones((n_steps, sel_constants.N_PANELS), dtype=np.float32),
        )
        exp = sel_config.SelectionExperimentConfig(
            dataset=sel_config.SelectionDatasetConfig(
                training_index_path="unused",
                audio_feature_type=sel_constants.AUDIO_TYPE_NONE,
                use_hold_state_input=True,
                use_panel_recency_input=True,
                use_difficulty_input=True,
                use_density_input=True,
            ),
            model=sel_config.SelectionModelConfig(
                model_type=sel_constants.MODEL_TYPE_DDC
            ),
            run=sel_config.SelectionRunConfig(),
        )
        mdl = _OverHoldDdcModel()
        unguarded = evaluation.generate_chart_autoregressive(
            mdl,
            chart,
            exp,
            device=torch.device("cpu"),
            greedy=False,
            temperature=0.7,
            top_p=0.95,
            enforce_validity=True,
            note_kind_rate_control=False,
            seed=3,
        )
        guarded = evaluation.generate_chart_autoregressive(
            mdl,
            chart,
            exp,
            device=torch.device("cpu"),
            greedy=False,
            temperature=0.7,
            top_p=0.95,
            enforce_validity=True,
            note_kind_rate_control=True,
            seed=3,
        )

        def _max_taps_while_held(codes: np.ndarray) -> int:
            active = [False] * 4
            taps = [0] * 4
            best = 0
            for c in codes:
                dig = sel_constants.ARROW_TO_DIGITS[int(c)]
                for p in range(4):
                    if int(dig[p]) == 3 and active[p]:
                        best = max(best, taps[p])
                        active[p] = False
                        taps[p] = 0
                if any(active) and any(int(dig[p]) in (1, 2) for p in range(4)):
                    for p in range(4):
                        if active[p]:
                            taps[p] += 1
                for p in range(4):
                    if int(dig[p]) == 2:
                        active[p] = True
                        taps[p] = 0
            return best

        self.assertGreater(_max_taps_while_held(unguarded), 6)
        self.assertLessEqual(_max_taps_while_held(guarded), 3)
        self.assertEqual(metrics.compute_chart_validity_violations(guarded)[0], 0)

    @unittest.skipUnless(
        importlib.util.find_spec("torch") is not None,
        "torch required for stepcovnet.selection.evaluation",
    )
    def test_crossover_penalty_reduces_crossovers_with_zero_default_drift(
        self,
    ) -> None:
        import torch

        from stepcovnet import metrics
        from stepcovnet.selection import config as sel_config
        from stepcovnet.selection import datasets as sel_datasets
        from stepcovnet.selection import evaluation, hold_state

        self.assertFalse(hold_state.is_crossed_stance(hold_state.FootStanceState()))
        self.assertFalse(
            hold_state.is_crossed_stance(
                hold_state.FootStanceState(foot_l_panel=0, foot_r_panel=3)
            )
        )
        self.assertTrue(
            hold_state.is_crossed_stance(
                hold_state.FootStanceState(foot_l_panel=3, foot_r_panel=0)
            )
        )

        class _CrossBiasDdcModel(torch.nn.Module):
            def forward(self, prev_t, aux_t, hidden=None, **_kwargs):  # noqa: ARG002
                step_idx = 0 if hidden is None else int(hidden[0][0, 0, 0].item())
                logits = torch.full(
                    (prev_t.shape[0], prev_t.shape[1], sel_constants.N_ARROW_CLASSES),
                    -10.0,
                    dtype=torch.float32,
                    device=prev_t.device,
                )
                for b_idx in range(prev_t.shape[1]):
                    phase = (step_idx + b_idx) % 4
                    if phase == 0:
                        logits[:, b_idx, 64] = 4.0  # L
                    elif phase == 1:
                        logits[:, b_idx, 4] = 4.0  # U (R foot; L=0, R=2)
                    elif phase == 2:
                        logits[:, b_idx, 1] = 3.0  # R (with alt L foot -> crosses!)
                        logits[:, b_idx, 64] = 2.4  # L (no crossover)
                        logits[:, b_idx, 16] = 2.0  # D (no crossover)
                    else:
                        logits[:, b_idx, 16] = 4.0  # D
                next_h = torch.full(
                    (1, prev_t.shape[0], 1),
                    float(step_idx + int(prev_t.shape[1])),
                    dtype=torch.float32,
                    device=prev_t.device,
                )
                return {"logits": logits, "hidden": (next_h, next_h)}

        n_steps = 32
        times = np.arange(n_steps, dtype=np.float64) * 0.25
        beats = np.arange(n_steps, dtype=np.float64) * 0.5
        chart = sel_datasets.SelectionChart(
            song_key="dummy_cross",
            difficulty="hard",
            meter=9,
            bpm=120.0,
            density=2.0,
            times_sec=times,
            beats=beats,
            arrow_codes=np.zeros((n_steps,), dtype=np.int64),
            delta_beat_prev=np.full((n_steps,), 0.5, dtype=np.float32),
            delta_beat_next=np.full((n_steps,), 0.5, dtype=np.float32),
            beat_phase=np.zeros((n_steps,), dtype=np.float32),
            hold_states=np.zeros((n_steps, sel_constants.N_PANELS), dtype=np.float32),
            audio_path="",
            panel_recency=np.ones((n_steps, sel_constants.N_PANELS), dtype=np.float32),
        )
        exp = sel_config.SelectionExperimentConfig(
            dataset=sel_config.SelectionDatasetConfig(
                training_index_path="unused",
                audio_feature_type=sel_constants.AUDIO_TYPE_NONE,
                use_hold_state_input=True,
                use_panel_recency_input=True,
                use_difficulty_input=True,
                use_density_input=True,
            ),
            model=sel_config.SelectionModelConfig(
                model_type=sel_constants.MODEL_TYPE_DDC
            ),
            run=sel_config.SelectionRunConfig(),
        )
        mdl = _CrossBiasDdcModel()
        base_default = evaluation.generate_chart_autoregressive(
            mdl,
            chart,
            exp,
            device=torch.device("cpu"),
            greedy=True,
            enforce_validity=True,
        )
        base_zero = evaluation.generate_chart_autoregressive(
            mdl,
            chart,
            exp,
            device=torch.device("cpu"),
            greedy=True,
            enforce_validity=True,
            crossover_penalty=0.0,
        )
        self.assertTrue(np.array_equal(base_default, base_zero))

        penalized_solo = evaluation.generate_chart_autoregressive(
            mdl,
            chart,
            exp,
            device=torch.device("cpu"),
            greedy=True,
            enforce_validity=True,
            crossover_penalty=2.0,
        )
        penalized_ens = evaluation.generate_chart_ensemble_autoregressive(
            [(mdl, exp)],
            [chart],
            [1.0],
            device=torch.device("cpu"),
            greedy=True,
            enforce_validity=True,
            crossover_penalty=2.0,
        )
        base_stats = playability.analyze_choreography(
            base_default, beats=beats, times=times
        )
        solo_stats = playability.analyze_choreography(
            penalized_solo, beats=beats, times=times
        )
        ens_stats = playability.analyze_choreography(
            penalized_ens, beats=beats, times=times
        )
        self.assertGreater(base_stats["crossover_rate"], 0.15)
        self.assertEqual(solo_stats["crossover_rate"], 0.0)
        self.assertEqual(ens_stats["crossover_rate"], 0.0)
        self.assertEqual(
            metrics.compute_chart_validity_violations(penalized_solo)[0], 0
        )
        self.assertEqual(metrics.compute_chart_validity_violations(penalized_ens)[0], 0)


if __name__ == "__main__":
    unittest.main()
