from __future__ import annotations

import unittest

import numpy as np
import torch

from stepcovnet.selection import config, constants, datasets, models
from stepcovnet.selection.evaluation import ensemble_generate


def _toy_chart(n_steps: int = 4) -> datasets.SelectionChart:
    return datasets.SelectionChart(
        song_key="song_ens_gen",
        difficulty="Challenge",
        meter=10,
        bpm=140.0,
        density=4.0,
        times_sec=np.linspace(0.0, 0.8, n_steps, dtype=np.float64),
        beats=np.linspace(0.0, 1.5, n_steps, dtype=np.float64),
        arrow_codes=np.ones((n_steps,), dtype=np.int64),
        delta_beat_prev=np.full((n_steps,), 0.5, dtype=np.float32),
        delta_beat_next=np.full((n_steps,), 0.5, dtype=np.float32),
        beat_phase=np.zeros((n_steps,), dtype=np.float32),
        hold_states=np.zeros((n_steps, 4), dtype=np.float32),
        audio_path="",
    )


class EnsembleGenerateTest(unittest.TestCase):
    def test_public_only_all_exports(self) -> None:
        self.assertTrue(all(not s.startswith("_") for s in ensemble_generate.__all__))
        for sym in ensemble_generate.__all__:
            self.assertTrue(hasattr(ensemble_generate, sym), sym)

    def test_single_and_batched_ensemble_generation(self) -> None:
        exp = config.SelectionExperimentConfig(
            dataset=config.SelectionDatasetConfig(
                training_index_path="idx.json",
                audio_feature_type=constants.AUDIO_TYPE_NONE,
                context_len=6,
            ),
            model=config.SelectionModelConfig(
                model_type=constants.MODEL_TYPE_DDC,
                lstm_units=8,
                lstm_layers=1,
            ),
            run=config.SelectionRunConfig(),
        )
        m1 = models.build_selection_model(exp).eval()
        m2 = models.build_selection_model(exp).eval()
        dev = torch.device("cpu")
        ch = _toy_chart(4)

        codes_single = ensemble_generate.generate_chart_ensemble_autoregressive(
            [(m1, exp), (m2, exp)],
            [ch, ch],
            [0.6, 0.4],
            device=dev,
            greedy=True,
            seed=42,
        )
        self.assertEqual(codes_single.shape, (4,))

        codes_batched = (
            ensemble_generate.generate_charts_ensemble_autoregressive_batched(
                [(m1, exp), (m2, exp)],
                [[ch, ch]],
                [0.6, 0.4],
                device=dev,
                greedy=True,
                seeds=[42],
            )
        )
        self.assertEqual(len(codes_batched), 1)
        self.assertEqual(codes_batched[0].shape, (4,))

    def test_s1_hold_rate_control_parity_zero_gt_leakage_and_validity(self) -> None:
        exp = config.SelectionExperimentConfig(
            dataset=config.SelectionDatasetConfig(
                training_index_path="idx.json",
                audio_feature_type=constants.AUDIO_TYPE_NONE,
                context_len=6,
            ),
            model=config.SelectionModelConfig(
                model_type=constants.MODEL_TYPE_DDC,
                lstm_units=8,
                lstm_layers=1,
            ),
            run=config.SelectionRunConfig(),
        )
        torch.manual_seed(0)
        m1 = models.build_selection_model(exp).eval()
        m2 = models.build_selection_model(exp).eval()
        dev = torch.device("cpu")
        n_steps = 12
        ch_a = _toy_chart(n_steps)
        ch_a.s1_hold_start_probs = np.array(
            [0.0, 0.35, 0.0, 0.35] * 3, dtype=np.float32
        )
        ch_b = _toy_chart(n_steps)
        ch_b.s1_hold_start_probs = ch_a.s1_hold_start_probs.copy()
        # Mutate GT arrow_codes completely to verify zero GT leakage.
        ch_b.arrow_codes = np.full((n_steps,), 128, dtype=np.int64)

        base_codes = ensemble_generate.generate_charts_ensemble_autoregressive_batched(
            [(m1, exp), (m2, exp)],
            [[ch_a, ch_a]],
            [0.6, 0.4],
            device=dev,
            greedy=False,
            note_kind_rate_control=True,
            seeds=[17],
        )
        zero_codes = ensemble_generate.generate_charts_ensemble_autoregressive_batched(
            [(m1, exp), (m2, exp)],
            [[ch_a, ch_a]],
            [0.6, 0.4],
            device=dev,
            greedy=False,
            note_kind_rate_control=True,
            s1_hold_rate_control=0.0,
            s1_hold_rc_gate=0.0,
            seeds=[17],
        )
        np.testing.assert_array_equal(zero_codes[0], base_codes[0])

        single_base = ensemble_generate.generate_chart_ensemble_autoregressive(
            [(m1, exp), (m2, exp)],
            [ch_a, ch_a],
            [0.6, 0.4],
            device=dev,
            greedy=False,
            note_kind_rate_control=True,
            seed=17,
        )
        single_zero = ensemble_generate.generate_chart_ensemble_autoregressive(
            [(m1, exp), (m2, exp)],
            [ch_a, ch_a],
            [0.6, 0.4],
            device=dev,
            greedy=False,
            note_kind_rate_control=True,
            s1_hold_rate_control=0.0,
            s1_hold_rc_gate=0.0,
            seed=17,
        )
        np.testing.assert_array_equal(single_zero, single_base)

        # Enabled S1 hold rate control ignores GT arrow_codes and preserves validity.
        s1_codes_a = ensemble_generate.generate_charts_ensemble_autoregressive_batched(
            [(m1, exp), (m2, exp)],
            [[ch_a, ch_a]],
            [0.6, 0.4],
            device=dev,
            greedy=False,
            note_kind_rate_control=True,
            s1_hold_rate_control=1.0,
            s1_hold_rc_gate=0.05,
            seeds=[17],
        )
        s1_codes_b = ensemble_generate.generate_charts_ensemble_autoregressive_batched(
            [(m1, exp), (m2, exp)],
            [[ch_b, ch_b]],
            [0.6, 0.4],
            device=dev,
            greedy=False,
            note_kind_rate_control=True,
            s1_hold_rate_control=1.0,
            s1_hold_rc_gate=0.05,
            seeds=[17],
        )
        np.testing.assert_array_equal(s1_codes_a[0], s1_codes_b[0])

        from stepcovnet.selection import hold_state

        holding = np.zeros(constants.N_PANELS, dtype=np.float32)
        for idx, code in enumerate(s1_codes_a[0]):
            legal = hold_state.valid_action_mask(
                holding, is_last_step=(idx == n_steps - 1)
            )
            self.assertTrue(bool(legal[int(code)]))
            holding = hold_state.update_hold_state(holding, int(code))


if __name__ == "__main__":
    unittest.main()
