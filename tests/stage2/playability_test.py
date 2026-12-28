from __future__ import annotations

import importlib.util
import unittest

import numpy as np

from stepcovnet.stage2 import constants as sel_constants
from stepcovnet.stage2 import playability
from tests.stage2._playability_helpers import _code


class PlayabilityTest(unittest.TestCase):
    """Unit tests for StepCOVNet selection playability metrics, hold guards, and top-p decoding."""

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

        # Completed hold exceeding every upper bucket edge hits the overflow bucket.
        long_codes = [_code(left=2)] + [_code(right=1)] * 17 + [_code(left=3)]
        long_beats = [float(i) * 0.5 for i in range(len(long_codes))]
        long_times = [float(i) * 0.25 for i in range(len(long_codes))]
        long_dist = playability.compute_hold_duration_distribution(
            long_codes, beats=long_beats, times=long_times
        )
        self.assertEqual(long_dist["steps"]["buckets"][">16"], 1)
        self.assertEqual(long_dist["beats"]["buckets"][">4.0"], 1)
        self.assertEqual(long_dist["seconds"]["buckets"][">2.0"], 1)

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
        self.assertEqual(empty["n_extreme_twists"], 0)
        self.assertEqual(empty["extreme_twist_rate"], 0.0)
        empty_holds = playability.compute_hold_duration_distribution([])
        self.assertEqual(empty_holds["steps"]["count"], 0)

        with self.assertRaises(ValueError):
            playability.analyze_choreography([256])

    @unittest.skipUnless(
        importlib.util.find_spec("torch") is not None,
        "torch required for stepcovnet.stage2.evaluation",
    )
    def test_kind_preserving_top_p_retains_hold_start_tail_and_respects_masks(
        self,
    ) -> None:
        from stepcovnet.stage2 import evaluation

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
        "torch required for stepcovnet.stage2.evaluation",
    )
    def test_hold_start_bias_emits_holds_with_zero_validity_violations(self) -> None:
        import torch

        from stepcovnet.core import metrics
        from stepcovnet.stage2 import config as sel_config
        from stepcovnet.stage2 import datasets as sel_datasets
        from stepcovnet.stage2 import evaluation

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
        "torch required for stepcovnet.stage2.evaluation",
    )
    def test_short_hold_chain_guard_blocks_mini_hold_loops_and_preserves_normal_holds(
        self,
    ) -> None:
        import torch

        from stepcovnet.core import metrics
        from stepcovnet.stage2 import config as sel_config
        from stepcovnet.stage2 import datasets as sel_datasets
        from stepcovnet.stage2 import evaluation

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

        # 2b. A single completed <=0.5b hold leaves general hold-starts unpenalized.
        out_single_short = evaluation._apply_short_hold_chain_guard(
            base,
            generated=[_code(up=2), _code(up=3)],
            beats=np.array([0.0, 0.5, 1.0], dtype=np.float64),
            t_idx=2,
            holding=np.zeros((sel_constants.N_PANELS,), dtype=np.float32),
            penalty=penalty,
        )
        np.testing.assert_array_equal(out_single_short, base)

        # 3. Escalating penalty across >=2 consecutive <=0.5b holds damps hold-starts.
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
            -2.0 * penalty,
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
                logits[:, :, _code(right=1)] = 0.9
                return {"logits": logits, "hidden": None}

        # 17 steps at 0.5-beat spacing spans an exact 8.0 beats so clean 1.0-beat
        # holds land on beat 8.0 without an end-of-chart 0.5-beat truncation.
        n_steps = 17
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

    def test_analyze_choreography_bit_exact_parity_with_step_biomech(self) -> None:
        rng = np.random.default_rng(20261219)
        for trial in range(40):
            n = int(rng.integers(0, 120))
            if trial % 4 == 0:
                codes = rng.integers(0, sel_constants.N_ARROW_CLASSES, size=n)
            else:
                pool = [
                    0,
                    1,
                    2,
                    3,
                    4,
                    8,
                    16,
                    32,
                    64,
                    128,
                    5,
                    9,
                    6,
                    10,
                    17,
                    18,
                    20,
                    33,
                    65,
                    66,
                    68,
                    129,
                    130,
                    132,
                    192,
                ]
                codes = rng.choice(pool, size=n).astype(np.int64)
            mode = trial % 4
            if mode == 0:
                beats = np.cumsum(rng.choice([0.125, 0.25, 0.5, 0.75, 1.0], size=n))
                times = beats * 0.45
            elif mode == 1:
                beats = np.cumsum(rng.choice([0.125, 0.25, 0.5, 0.75, 1.0], size=n))
                times = None
            elif mode == 2:
                beats = None
                times = np.cumsum(rng.uniform(0.05, 0.45, size=n))
            else:
                beats = None
                times = None

            actual = playability.analyze_choreography(codes, beats=beats, times=times)

            st = playability.BioMechState()
            n_active = n_single = n_trans = n_triples = 0
            n_ds = n_fs = n_jack = n_slow = n_cross = n_twist = 0
            n_candle = n_jump = n_hand = 0
            prev_was_single = False
            prev_single_len = 0
            for i in range(n):
                row = sel_constants.ARROW_TO_DIGITS[int(codes[i])]
                pressed_cnt = int(np.sum((row == 1) | (row == 2)))
                st, tr = playability.step_biomech_transition(
                    st,
                    int(codes[i]),
                    beat=float(beats[i]) if beats is not None else None,
                    time_sec=float(times[i]) if times is not None else None,
                )
                if pressed_cnt == 0:
                    continue
                n_active += 1
                if tr.is_hand:
                    n_hand += 1
                if tr.is_jump:
                    n_jump += 1
                    prev_was_single = False
                    prev_single_len = 0
                    continue
                n_single += 1
                if prev_was_single:
                    n_trans += 1
                if tr.doublestep:
                    n_ds += 1
                if tr.footswitch:
                    n_fs += 1
                if tr.fast_jack:
                    n_jack += 1
                if tr.slow_repeat:
                    n_slow += 1
                if tr.crossover:
                    n_cross += 1
                if tr.extreme_twist:
                    n_twist += 1
                prev_single_len += 1
                if prev_single_len >= 3:
                    n_triples += 1
                if tr.candle:
                    n_candle += 1
                prev_was_single = True

            self.assertEqual(actual["n_steps"], n)
            self.assertEqual(actual["n_active_steps"], n_active)
            self.assertEqual(actual["n_single_steps"], n_single)
            self.assertEqual(actual["n_single_transitions"], n_trans)
            self.assertEqual(actual["n_single_triples"], n_triples)
            self.assertEqual(actual["n_doublesteps"], n_ds)
            self.assertEqual(actual["n_footswitches"], n_fs)
            self.assertEqual(actual["n_jacks"], n_jack)
            self.assertEqual(actual["n_slow_repeats"], n_slow)
            self.assertEqual(actual["n_crossovers"], n_cross)
            self.assertEqual(actual["n_extreme_twists"], n_twist)
            self.assertEqual(actual["n_candles"], n_candle)
            self.assertEqual(actual["n_jumps"], n_jump)
            self.assertEqual(actual["n_hands"], n_hand)
            self.assertEqual(
                actual["doublestep_rate"],
                float(n_ds / n_trans) if n_trans > 0 else 0.0,
            )
            self.assertEqual(
                actual["footswitch_rate"],
                float(n_fs / n_trans) if n_trans > 0 else 0.0,
            )
            self.assertEqual(
                actual["jack_rate"],
                float(n_jack / n_trans) if n_trans > 0 else 0.0,
            )
            self.assertEqual(
                actual["slow_repeat_rate"],
                float(n_slow / n_trans) if n_trans > 0 else 0.0,
            )
            self.assertEqual(
                actual["crossover_rate"],
                float(n_cross / n_single) if n_single > 0 else 0.0,
            )
            self.assertEqual(
                actual["extreme_twist_rate"],
                float(n_twist / n_single) if n_single > 0 else 0.0,
            )
            self.assertEqual(
                actual["candle_rate"],
                float(n_candle / n_triples) if n_triples > 0 else 0.0,
            )
            self.assertEqual(actual["jump_rate"], float(n_jump / n) if n > 0 else 0.0)
            self.assertEqual(actual["hand_rate"], float(n_hand / n) if n > 0 else 0.0)

    def test_playability_step_validation_nested_hold_and_no_gt_report(self) -> None:
        from stepcovnet.stage2 import playability

        # Invalid action_code raises ValueError.
        with self.assertRaisesRegex(ValueError, "action_code"):
            playability.step_biomech_transition(playability.BioMechState(), -1)
        # First transition (prev_idx=None) and untimed deltas.
        st0 = playability.BioMechState()
        st1, _ = playability.step_biomech_transition(st0, 64, beat=0.0, time_sec=0.0)
        st2, _ = playability.step_biomech_transition(st1, 16, beat=0.5, time_sec=0.25)
        self.assertIsNotNone(st2)
        # Nested hold start + completed hold with beats & times=None.
        codes = np.array([128, 128, 192], dtype=np.int64)
        hd = playability.compute_hold_duration_distribution(
            codes, beats=None, times=None
        )
        self.assertEqual(hd["n_nested_holds"], 1)
        self.assertEqual(hd["n_completed_holds"], 1)
        # Report without gt_codes omits gt_* and confusion.
        rep = playability.analyze_playability(codes)
        self.assertNotIn("gt_choreography", rep)
        self.assertNotIn("confusion", rep)
        # Pairwise delta helper on prev_idx=None.
        self.assertEqual(
            playability.analyze_choreography(
                np.array([64, 16], dtype=np.int64), beats=None, times=None
            )["n_steps"],
            2,
        )

    def test_torso_facing_crossovers_and_smooth_spins(self) -> None:
        left = _code(left=1)
        down = _code(down=1)
        up = _code(up=1)
        right = _code(right=1)

        # Normal L-R alternation stays at 0 deg.
        st = playability.BioMechState()
        for c in (left, right, left, right):
            st, tr = playability.step_biomech_transition(st, c)
            self.assertEqual(st.facing_deg, 0.0)
            self.assertFalse(tr.extreme_twist)

        # Standard crossovers stay within +-135 deg with zero extreme twists.
        crossovers = (
            [left, down, right],
            [left, down, right, down, left],
            [right, up, left],
            [right, up, left, up, right],
            [left, up, right, up, left],
            [right, down, left, down, right],
        )
        for seq in crossovers:
            st = playability.BioMechState()
            for c in seq:
                st, tr = playability.step_biomech_transition(st, c)
                self.assertLessEqual(abs(st.facing_deg), 135.0)
                self.assertFalse(tr.extreme_twist)
            summary = playability.analyze_choreography(seq)
            self.assertEqual(summary["n_extreme_twists"], 0)
            self.assertEqual(summary["extreme_twist_rate"], 0.0)

        # All 4 smooth 360-deg spins unwind cleanly to +-360 deg without extreme twists.
        spins = (
            ([left, down, right, up, left, right], -360.0),
            ([left, up, right, down, left, right], 360.0),
            ([right, up, left, down, right, left], -360.0),
            ([right, down, left, up, right, left], 360.0),
        )
        for seq, expected_final_deg in spins:
            st = playability.BioMechState()
            for c in seq:
                st, tr = playability.step_biomech_transition(st, c)
                self.assertFalse(tr.extreme_twist)
            self.assertAlmostEqual(st.facing_deg, expected_final_deg)
            summary = playability.analyze_choreography(seq)
            self.assertEqual(summary["n_extreme_twists"], 0)

        # Double 360-deg spin and spin followed by a normal crossover stay clean.
        double_spin = [left, down, right, up, left, down, right, up, left]
        self.assertEqual(
            playability.analyze_choreography(double_spin)["n_extreme_twists"], 0
        )
        spin_then_cross = [left, down, right, up, left, right, down, right, down]
        self.assertEqual(
            playability.analyze_choreography(spin_then_cross)["n_extreme_twists"], 0
        )

    def test_torso_facing_extreme_twists_holds_and_jump_reset(self) -> None:
        left = _code(left=1)
        down = _code(down=1)
        up = _code(up=1)
        right = _code(right=1)
        hold_up = _code(up=2)
        rel_up = _code(up=3)

        # Smooth 45-deg/90-deg continuation into sideways +-90 deg normalizes cleanly
        # without flagging subsequent sideways steps (regression for Common World Domination).
        sideways_spin = [left, down, right, up, down]
        st = playability.BioMechState()
        for c in sideways_spin:
            st, tr = playability.step_biomech_transition(st, c)
            self.assertFalse(tr.extreme_twist)
        self.assertAlmostEqual(st.facing_deg, -270.0)
        self.assertAlmostEqual(st.spin_deg, 90.0)
        # Continuing sideways hovering at +-90 deg (D<->U) produces 0 extreme twists.
        for c in (up, down, up, down, up):
            st, tr = playability.step_biomech_transition(st, c)
            self.assertFalse(tr.extreme_twist)
        self.assertEqual(
            playability.analyze_choreography(sideways_spin)["n_extreme_twists"], 0
        )

        # Genuine involuntary >=225 deg back-turned stalls and paused/abrupt twists flag True.
        stall_res = playability.analyze_choreography([left, down, right, up, right])
        self.assertEqual(stall_res["n_extreme_twists"], 1)
        self.assertAlmostEqual(float(stall_res["extreme_twist_rate"]), 1.0 / 5.0)

        pause_twist = [left, down, right, right, up]
        st = playability.BioMechState()
        flags = []
        for c in pause_twist:
            st, tr = playability.step_biomech_transition(st, c)
            flags.append(tr.extreme_twist)
        self.assertEqual(flags, [False, False, False, False, True])
        self.assertAlmostEqual(st.facing_deg, -225.0)

        hold_seq = [left, down, right, right, hold_up, rel_up]
        st = playability.BioMechState()
        for idx, c in enumerate(hold_seq):
            st, tr = playability.step_biomech_transition(st, c)
            if idx == 4:
                self.assertTrue(tr.extreme_twist)
                self.assertAlmostEqual(st.facing_deg, -225.0)
                deg_before_rel = st.facing_deg
            elif idx == 5:
                self.assertFalse(tr.extreme_twist)
                self.assertAlmostEqual(st.facing_deg, deg_before_rel)

        # Reversing from -270 deg back into -225 deg after pause stays flagged.
        rev_res = playability.analyze_choreography(
            [left, down, right, right, up, right]
        )
        self.assertEqual(rev_res["n_extreme_twists"], 2)
        self.assertAlmostEqual(float(rev_res["extreme_twist_rate"]), 2.0 / 6.0)

        # Jumps cleanly reset cumulative facing_deg, spin_deg, and prev_facing_delta_deg.
        for jump_code in (_code(left=1, right=1), _code(down=1, up=1)):
            st = playability.BioMechState()
            for c in (left, down, right, up):
                st, _ = playability.step_biomech_transition(st, c)
            self.assertAlmostEqual(st.facing_deg, -225.0)
            st, tr_j = playability.step_biomech_transition(st, jump_code)
            self.assertTrue(tr_j.is_jump)
            self.assertFalse(tr_j.extreme_twist)
            self.assertEqual(st.facing_deg, 0.0)
            self.assertEqual(st.spin_deg, 0.0)
            self.assertEqual(st.prev_facing_delta_deg, 0.0)
            st, tr_after = playability.step_biomech_transition(st, down)
            self.assertFalse(tr_after.extreme_twist)
            st, tr_after2 = playability.step_biomech_transition(st, right)
            self.assertFalse(tr_after2.extreme_twist)

        # Zero-span same-panel stance (2,2) resets facing_deg, spin_deg, and delta_deg
        # to 0.0 (preserving spin_deg == facing_deg mod 360) so footswitches on Up never
        # desynchronize or unwrap into a bogus +225 deg twist on Easy charts.
        st_easy = playability.BioMechState(
            foot_l_panel=2,
            foot_r_panel=1,
            last_foot="L",
            facing_deg=270.0,
            spin_deg=180.0,
            prev_facing_delta_deg=45.0,
        )
        st_easy, tr_ov = playability.step_biomech_transition(st_easy, up)
        self.assertFalse(tr_ov.extreme_twist)
        self.assertEqual(st_easy.facing_deg, 0.0)
        self.assertEqual(st_easy.spin_deg, 0.0)
        self.assertEqual(st_easy.prev_facing_delta_deg, 0.0)
        st_easy, tr_after_ov = playability.step_biomech_transition(st_easy, left)
        self.assertFalse(tr_after_ov.extreme_twist)
        self.assertLessEqual(abs(st_easy.spin_deg), 180.0)

        # Front-facing zero-crossover U-D-D-U-R ([4, 16, 16, 4, 1]) stays twist-free.
        uddur = playability.analyze_choreography([up, down, down, up, right])
        self.assertEqual(uddur["n_crossovers"], 0)
        self.assertEqual(uddur["n_extreme_twists"], 0)
        self.assertEqual(uddur["extreme_twist_rate"], 0.0)

        # Negative-sign 180 flip followed by -45 deg into -225 deg still triggers twist
        # because the 180 deg flip is not a smooth <=90 deg spin step.
        st_neg_180 = playability.BioMechState(
            foot_l_panel=3,
            foot_r_panel=3,
            last_foot="L",
            facing_deg=0.0,
            spin_deg=0.0,
            prev_facing_delta_deg=-90.0,
        )
        st_neg_180, tr_flip = playability.step_biomech_transition(st_neg_180, left)
        self.assertFalse(tr_flip.extreme_twist)
        self.assertAlmostEqual(st_neg_180.facing_deg, -180.0)
        st_neg_180, tr_over = playability.step_biomech_transition(st_neg_180, down)
        self.assertTrue(tr_over.extreme_twist)
        self.assertAlmostEqual(st_neg_180.facing_deg, -225.0)

        # Same-sign 45 deg continuation into 225 deg from 180 deg is smooth (not flagged)
        # and continuing another 45 deg into 270 deg normalizes sideways to -90 deg.
        st_smooth_45 = playability.BioMechState(
            foot_l_panel=3,
            foot_r_panel=0,
            last_foot="R",
            facing_deg=180.0,
            spin_deg=180.0,
            prev_facing_delta_deg=45.0,
        )
        st_smooth_45, tr_225 = playability.step_biomech_transition(st_smooth_45, up)
        self.assertFalse(tr_225.extreme_twist)
        self.assertAlmostEqual(st_smooth_45.facing_deg, 225.0)
        st_smooth_45, tr_270 = playability.step_biomech_transition(st_smooth_45, down)
        self.assertFalse(tr_270.extreme_twist)
        self.assertAlmostEqual(st_smooth_45.facing_deg, 270.0)
        self.assertAlmostEqual(st_smooth_45.spin_deg, -90.0)


if __name__ == "__main__":
    unittest.main()
