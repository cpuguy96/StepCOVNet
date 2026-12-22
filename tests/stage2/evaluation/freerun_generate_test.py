from __future__ import annotations

import unittest

import numpy as np
import torch

from stepcovnet.stage2 import config, constants, datasets, evaluation, models
from stepcovnet.stage2.evaluation import freerun_generate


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

    def test_freerun_generate_edge_cases_and_tpu_fallback(self) -> None:
        from unittest import mock

        dev = torch.device("cpu")
        exp_ddc = config.SelectionExperimentConfig(
            dataset=config.SelectionDatasetConfig(
                training_index_path="idx.json",
                audio_feature_type=constants.AUDIO_TYPE_NONE,
                context_len=4,
            ),
            model=config.SelectionModelConfig(
                model_type=constants.MODEL_TYPE_DDC, lstm_units=8, lstm_layers=1
            ),
            run=config.SelectionRunConfig(),
        )
        mdl_ddc = models.build_selection_model(exp_ddc).eval()
        ch = _toy_chart(5)
        ch_empty = _toy_chart(0)

        self.assertEqual(
            freerun_generate.generate_charts_autoregressive_batched(
                mdl_ddc, [], exp_ddc, device=dev
            ),
            [],
        )
        with self.assertRaises(ValueError):
            freerun_generate.generate_charts_autoregressive_batched(
                mdl_ddc, [ch], exp_ddc, device=dev, seeds=[1, 2]
            )
        out_mix = freerun_generate.generate_charts_autoregressive_batched(
            mdl_ddc, [ch_empty, ch], exp_ddc, device=dev, weight_int8=True
        )
        self.assertEqual(out_mix[0].size, 0)
        self.assertEqual(out_mix[1].size, 5)

        exp_ddcl = config.SelectionExperimentConfig(
            dataset=exp_ddc.dataset,
            model=config.SelectionModelConfig(
                model_type=constants.MODEL_TYPE_DDCL,
                lstm_units=8,
                lstm_layers=1,
                convlstm_filters=(4, 4),
            ),
            run=exp_ddc.run,
        )
        mdl_ddcl = models.build_selection_model(exp_ddcl).eval()
        out_ddcl = freerun_generate.generate_charts_autoregressive_batched(
            mdl_ddcl, [ch], exp_ddcl, device=dev
        )
        self.assertEqual(out_ddcl[0].size, 5)

        exp_it = config.SelectionExperimentConfig(
            dataset=exp_ddc.dataset,
            model=config.SelectionModelConfig(
                model_type=constants.MODEL_TYPE_ITGPT,
                d_model=16,
                n_heads=2,
                n_audio_layers=0,
                n_pre_cross_layers=1,
                n_cross_layers=0,
                n_post_cross_layers=1,
            ),
            run=exp_ddc.run,
        )
        mdl_it = models.build_selection_model(exp_it).eval()
        out_it = freerun_generate.generate_charts_autoregressive_batched(
            mdl_it,
            [_toy_chart(3), _toy_chart(6)],
            exp_it,
            device=dev,
            freerun_cache_mode="off",
        )
        self.assertEqual([c.size for c in out_it], [3, 6])

        with (
            mock.patch.object(
                freerun_generate.runtime,
                "is_tpu_device",
                return_value=True,
                autospec=True,
            ),
            mock.patch.object(
                mdl_ddc, "to", return_value=mdl_ddc, autospec=True
            ) as spy_to,
        ):
            rep_tpu = freerun_generate.evaluate_freerun_charts(
                mdl_ddc, [ch_empty, ch], exp_ddc, device=dev
            )
        self.assertEqual(rep_tpu["n_charts"], 1)
        self.assertGreaterEqual(spy_to.call_count, 2)


if __name__ == "__main__":
    unittest.main()
