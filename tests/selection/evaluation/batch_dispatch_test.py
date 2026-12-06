"""Public-API tests for stepcovnet.selection.evaluation.batch_dispatch."""

from __future__ import annotations

import unittest

import numpy as np
import torch

from stepcovnet import metrics
from stepcovnet.selection import config, constants, datasets, models
from stepcovnet.selection.evaluation import batch_dispatch


def _toy_chart(n_steps: int = 5) -> datasets.SelectionChart:
    return datasets.SelectionChart(
        song_key="song_batch",
        difficulty="Hard",
        meter=8,
        bpm=130.0,
        density=3.0,
        times_sec=np.linspace(0.0, 1.0, n_steps, dtype=np.float64),
        beats=np.linspace(0.0, 2.0, n_steps, dtype=np.float64),
        arrow_codes=np.ones((n_steps,), dtype=np.int64),
        delta_beat_prev=np.full((n_steps,), 0.5, dtype=np.float32),
        delta_beat_next=np.full((n_steps,), 0.5, dtype=np.float32),
        beat_phase=np.zeros((n_steps,), dtype=np.float32),
        hold_states=np.zeros((n_steps, 4), dtype=np.float32),
        audio_path="",
    )


class BatchDispatchTest(unittest.TestCase):
    def test_public_only_all_exports(self) -> None:
        self.assertTrue(all(not s.startswith("_") for s in batch_dispatch.__all__))
        for sym in batch_dispatch.__all__:
            self.assertTrue(hasattr(batch_dispatch, sym), sym)

    def test_predict_batched_and_accumulate_metrics(self) -> None:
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
        charts = [_toy_chart(5), _toy_chart(4)]

        logits_list = batch_dispatch.predict_charts_logits_batched(
            mdl, charts, exp, device=dev, k4_tta=False
        )
        self.assertEqual([x.shape for x in logits_list], [(5, 256), (4, 256)])

        k4_list, m0_list = batch_dispatch.predict_charts_logits_single_and_k4_batched(
            mdl, charts, exp, device=dev, blend_mode="logits"
        )
        self.assertEqual(len(k4_list), 2)
        self.assertEqual(len(m0_list), 2)

        totals: dict[str, float] = {
            "n_steps": 0.0,
            "loss_sum": 0.0,
            "top1_hits": 0.0,
        }
        macro_lists: dict[str, list[float]] = {
            "top1_acc": [],
            "top2_acc": [],
            "hold_acc": [],
        }
        by_diff: dict[str, dict[str, float]] = {}
        batch_dispatch.accumulate_chart_eval_metrics(
            charts[0],
            logits_list[0],
            totals,
            macro_lists,
            by_diff,
            metrics.ArrowDistributionMatchMetric(),
            metrics.ArrowNoteKindDistributionMetric(),
        )
        self.assertEqual(totals["n_steps"], 5.0)
        self.assertIn("Hard", by_diff)


if __name__ == "__main__":
    unittest.main()
