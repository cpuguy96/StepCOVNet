from __future__ import annotations

import unittest

import numpy as np
import torch

from stepcovnet import runtime
from stepcovnet.stage2 import config, constants, datasets, models
from stepcovnet.stage2.evaluation import metrics_eval


def _toy_chart(n_steps: int = 5) -> datasets.SelectionChart:
    return datasets.SelectionChart(
        song_key="song_met",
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


class MetricsEvalTest(unittest.TestCase):
    def test_public_only_all_exports(self) -> None:
        self.assertTrue(all(not s.startswith("_") for s in metrics_eval.__all__))
        for sym in metrics_eval.__all__:
            self.assertTrue(hasattr(metrics_eval, sym), sym)

    def test_evaluate_selection_charts_and_ema(self) -> None:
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
        charts = [_toy_chart(5)]

        acc = metrics_eval.SelectionEvalAccumulator(1, constants.GROUNDING_NONE)
        acc.add_chart(
            0,
            charts[0],
            np.zeros((5, constants.N_ARROW_CLASSES)),
            np.zeros((5, constants.N_ARROW_CLASSES)),
        )
        self.assertIn("micro", acc.finalize())

        rep = metrics_eval.evaluate_selection_charts(mdl, charts, exp, device=dev)
        self.assertEqual(rep["micro"]["n_steps"], 5)

        m0_rep, k4_rep, cap_k4, cap_m0 = (
            metrics_eval.evaluate_selection_charts_k4_and_m0(
                mdl, charts, exp, device=dev, capture_logits=True
            )
        )
        self.assertIn("micro", m0_rep)
        self.assertIn("micro", k4_rep)
        assert cap_k4 is not None and cap_m0 is not None
        self.assertEqual(len(cap_k4), 1)
        self.assertEqual(len(cap_m0), 1)
        k4_nocap, m0_nocap, ck, cm = metrics_eval.evaluate_selection_charts_k4_and_m0(
            mdl, charts, exp, device=dev, capture_logits=False
        )
        self.assertIn("micro", k4_nocap)
        self.assertIn("micro", m0_nocap)
        self.assertIsNone(ck)
        self.assertIsNone(cm)

        ema = runtime.ModelEMA(mdl, momentum=0.9)
        raw_rep, ema_rep = metrics_eval.evaluate_selection_charts_with_ema(
            mdl, charts, exp, ema=ema, device=dev
        )
        self.assertIn("micro", raw_rep)
        self.assertIn("micro", ema_rep)

        grounding = metrics_eval.diagnose_selection_grounding(
            mdl, charts, exp, device=dev, precomputed_none=rep
        )
        self.assertIn("loss_delta_shuffle", grounding["deltas"])

        # TPU path in evaluate_selection_charts_with_ema.
        from unittest import mock

        with mock.patch.object(
            metrics_eval.runtime, "is_tpu_device", return_value=True, autospec=True
        ):
            t_raw, t_ema = metrics_eval.evaluate_selection_charts_with_ema(
                mdl, charts, exp, ema=ema, device=dev
            )
        self.assertIn("micro", t_raw)
        self.assertIn("micro", t_ema)


if __name__ == "__main__":
    unittest.main()
