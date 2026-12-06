"""Public-API tests for stepcovnet.selection.evaluation.chart_eval."""

from __future__ import annotations

import unittest

import numpy as np
import torch

from stepcovnet.selection import config, constants, datasets, models
from stepcovnet.selection.evaluation import chart_eval


def _toy_chart(n_steps: int = 5) -> datasets.SelectionChart:
    return datasets.SelectionChart(
        song_key="song_chart",
        difficulty="Challenge",
        meter=10,
        bpm=150.0,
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


class ChartEvalTest(unittest.TestCase):
    def test_public_only_all_exports(self) -> None:
        self.assertTrue(all(not s.startswith("_") for s in chart_eval.__all__))
        for sym in chart_eval.__all__:
            self.assertTrue(hasattr(chart_eval, sym), sym)

    def test_predict_chart_k4_tta_and_score(self) -> None:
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

        logits = chart_eval.predict_chart_logits(mdl, ch, exp, device=dev)
        self.assertEqual(logits.shape, (5, constants.N_ARROW_CLASSES))

        k4_logits = chart_eval.predict_chart_logits_k4_tta(
            mdl, ch, exp, device=dev, blend_mode="logits"
        )
        self.assertEqual(k4_logits.shape, (5, constants.N_ARROW_CLASSES))

        score = chart_eval.score_chart_logits(logits, ch.arrow_codes)
        self.assertIn("loss", score)
        self.assertIn("top1_hits", score)

        fin_list, m0_list = chart_eval.predict_selection_chart_batch(
            mdl,
            [(0, ch)],
            exp,
            device=dev,
            audio_corruption=constants.GROUNDING_NONE,
            seed=0,
            k4_tta=False,
            k4_tta_blend_mode="logits",
            k4_tta_keep_step0=True,
            eval_amp=None,
            ema_swapper=None,
        )
        assert fin_list is not None
        self.assertIsNone(m0_list)
        self.assertEqual(len(fin_list), 1)


if __name__ == "__main__":
    unittest.main()
