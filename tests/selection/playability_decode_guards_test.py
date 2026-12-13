from __future__ import annotations

import importlib.util
import unittest

import numpy as np

from stepcovnet.selection import constants as sel_constants
from stepcovnet.selection import playability


class PlayabilityDecodeGuardsTest(unittest.TestCase):
    """Unit tests for playability decoding controllers, active-hold guards, and crossover penalties."""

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

        from stepcovnet.core import metrics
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
        # Guard blocks positive hold boost when gap < 0.50 beats or hold active.
        short_out = med_ctrl.apply(
            raw,
            holding=np.zeros((sel_constants.N_PANELS,), dtype=np.float32),
            delta_beat_next=0.25,
        )
        self.assertTrue(np.allclose(short_out[sel_constants.IS_HOLD_START_CLASS], 0.0))
        half_beat_out = med_ctrl.apply(
            raw,
            holding=np.zeros((sel_constants.N_PANELS,), dtype=np.float32),
            delta_beat_next=0.50,
        )
        self.assertGreater(float(half_beat_out[single_holds][0]), 0.5)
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
                    logits[..., hold_s] = 0.4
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

        from stepcovnet.core import metrics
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
                # Always prefers hold start (0002) at step 0, then endless D/U taps (16=0100, 4=0010) while holding R!
                logits[..., 2] = 6.0
                logits[..., 16] = 4.0
                logits[..., 4] = 4.0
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

        from stepcovnet.core import metrics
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

        # Negative crossover_penalty & crossover_deadband lift borderline crossovers
        # with 0.0 parity when 0.0 and doublestep == 0 preserved.
        class _BorderlineCrossDdcModel(torch.nn.Module):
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
                        logits[:, b_idx, 64] = 3.2  # L (uncrossed winner by 0.6)
                        logits[:, b_idx, 1] = 2.6  # R (crossed, raw_p > 0.30)
                        logits[:, b_idx, 16] = 1.0  # D
                    else:
                        logits[:, b_idx, 16] = 4.0  # D
                next_h = torch.full(
                    (1, prev_t.shape[0], 1),
                    float(step_idx + int(prev_t.shape[1])),
                    dtype=torch.float32,
                    device=prev_t.device,
                )
                return {"logits": logits, "hidden": (next_h, next_h)}

        mdl_b = _BorderlineCrossDdcModel()
        b_def = evaluation.generate_chart_autoregressive(
            mdl_b, chart, exp, device=torch.device("cpu"), greedy=True
        )
        b_zero = evaluation.generate_chart_autoregressive(
            mdl_b,
            chart,
            exp,
            device=torch.device("cpu"),
            greedy=True,
            crossover_penalty=0.0,
            crossover_deadband=0.0,
        )
        self.assertTrue(np.array_equal(b_def, b_zero))

        b_bonus = evaluation.generate_chart_autoregressive(
            mdl_b,
            chart,
            exp,
            device=torch.device("cpu"),
            greedy=True,
            crossover_penalty=-1.5,
        )
        b_db = evaluation.generate_chart_autoregressive(
            mdl_b,
            chart,
            exp,
            device=torch.device("cpu"),
            greedy=True,
            crossover_deadband=1.5,
        )
        b_ens_db = evaluation.generate_charts_ensemble_autoregressive_batched(
            [(mdl_b, exp)],
            [[chart]],
            [1.0],
            device=torch.device("cpu"),
            greedy=True,
            crossover_deadband=1.5,
        )[0]
        b_def_stats = playability.analyze_choreography(b_def, beats=beats, times=times)
        self.assertEqual(b_def_stats["crossover_rate"], 0.0)
        for cand_codes in (b_bonus, b_db, b_ens_db):
            st = playability.analyze_choreography(cand_codes, beats=beats, times=times)
            self.assertGreater(st["crossover_rate"], 0.15)
            self.assertEqual(st["doublestep_rate"], 0.0)
            self.assertEqual(
                metrics.compute_chart_validity_violations(cand_codes)[0], 0
            )


if __name__ == "__main__":
    unittest.main()
