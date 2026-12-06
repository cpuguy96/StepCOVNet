"""Public-API tests for stepcovnet.selection.evaluation.ensemble_generate."""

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


if __name__ == "__main__":
    unittest.main()
