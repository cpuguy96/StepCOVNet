"""Public-API tests for stepcovnet.selection.evaluation.freerun_generate."""

from __future__ import annotations

import unittest

import numpy as np
import torch

from stepcovnet.selection import config, constants, datasets, evaluation, models
from stepcovnet.selection.evaluation import freerun_generate


def _toy_chart(n_steps: int = 5) -> datasets.SelectionChart:
    return datasets.SelectionChart(
        song_key="song_fg",
        difficulty="Challenge",
        meter=10,
        bpm=140.0,
        density=4.0,
        times_sec=np.linspace(0.0, 1.0, n_steps, dtype=np.float64),
        beats=np.linspace(0.0, 2.0, n_steps, dtype=np.float64),
        arrow_codes=np.ones((n_steps,), dtype=np.int64),
        delta_beat_prev=np.full((n_steps,), 0.5, dtype=np.float32),
        delta_beat_next=np.full((n_steps,), 0.5, dtype=np.float32),
        beat_phase=np.zeros((n_steps,), dtype=np.float32),
        hold_states=np.zeros((n_steps, 4), dtype=np.float32),
        audio_path="",
    )


class FreerunGenerateTest(unittest.TestCase):
    def test_public_only_all_exports_and_facade_compat(self) -> None:
        self.assertTrue(all(not s.startswith("_") for s in freerun_generate.__all__))
        for sym in freerun_generate.__all__:
            self.assertTrue(hasattr(freerun_generate, sym), sym)
        self.assertTrue(all(not s.startswith("_") for s in evaluation.__all__))
        self.assertTrue(hasattr(evaluation, "_sample_from_logits"))
        self.assertTrue(hasattr(evaluation, "runtime"))

    def test_generate_and_evaluate_freerun_charts(self) -> None:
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
        mdl = models.build_selection_model(exp).eval()
        dev = torch.device("cpu")
        ch = _toy_chart(5)

        single = freerun_generate.generate_chart_autoregressive(
            mdl, ch, exp, device=dev, greedy=True, seed=0
        )
        self.assertEqual(single.shape, (5,))

        batched = freerun_generate.generate_charts_autoregressive_batched(
            mdl, [ch, ch], exp, device=dev, greedy=True, seeds=[0, 1]
        )
        self.assertEqual([c.shape for c in batched], [(5,), (5,)])

        rep = freerun_generate.evaluate_freerun_charts(
            mdl, [ch], exp, device=dev, greedy=True, seed=0
        )
        self.assertEqual(rep["n_charts"], 1)


if __name__ == "__main__":
    unittest.main()
