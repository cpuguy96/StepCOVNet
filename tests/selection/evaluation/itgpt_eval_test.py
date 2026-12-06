"""Public-API tests for stepcovnet.selection.evaluation.itgpt_eval."""

from __future__ import annotations

import unittest

import numpy as np
import torch

from stepcovnet.selection import config, constants, datasets, models
from stepcovnet.selection.evaluation import itgpt_eval


def _toy_chart(n_steps: int = 6) -> datasets.SelectionChart:
    return datasets.SelectionChart(
        song_key="song_a",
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


class ItgptEvalTest(unittest.TestCase):
    def test_public_only_all_exports(self) -> None:
        self.assertTrue(all(not s.startswith("_") for s in itgpt_eval.__all__))
        for sym in itgpt_eval.__all__:
            self.assertTrue(hasattr(itgpt_eval, sym), sym)

    def test_sliding_windows_and_chart_batch(self) -> None:
        wins = itgpt_eval.compute_itgpt_sliding_windows(7, 4)
        self.assertGreaterEqual(len(wins), 2)
        self.assertEqual(wins[0], (0, 4, 0))

        exp = config.SelectionExperimentConfig(
            dataset=config.SelectionDatasetConfig(
                training_index_path="idx.json",
                audio_feature_type=constants.AUDIO_TYPE_NONE,
                context_len=4,
            ),
            model=config.SelectionModelConfig(
                model_type=constants.MODEL_TYPE_ITGPT,
                d_model=16,
                n_heads=2,
                n_audio_layers=1,
                n_pre_cross_layers=1,
                n_cross_layers=1,
                n_post_cross_layers=1,
            ),
            run=config.SelectionRunConfig(),
        )
        mdl = models.build_selection_model(exp).eval()
        dev = torch.device("cpu")
        ch = _toy_chart(6)
        aux_dim = datasets.build_aux_features(ch, exp.dataset).shape[1]
        prev_win = np.zeros((4,), dtype=np.int64)
        aux_win = np.zeros((4, aux_dim), dtype=np.float32)
        out = itgpt_eval.run_itgpt_window(
            mdl,
            prev_win,
            aux_win,
            None,
            ctx=4,
            device=dev,
            pad_to_ctx=False,
            amp_dtype=None,
        )
        self.assertEqual(out.shape, (4, constants.N_ARROW_CLASSES))

        logits = itgpt_eval.predict_itgpt_chart_batch(
            mdl,
            np.zeros((1, 6), dtype=np.int64),
            np.zeros((1, 6, aux_dim), dtype=np.float32),
            None,
            ctx=4,
            device=dev,
            pad_to_ctx=False,
            amp_dtype=None,
        )
        self.assertEqual(logits.shape, (1, 6, constants.N_ARROW_CLASSES))

        recorded: list[tuple[int, np.ndarray]] = []
        itgpt_eval.dispatch_itgpt_charts_window_batched(
            mdl,
            [(0, _toy_chart(6))],
            exp,
            device=dev,
            audio_corruption=constants.GROUNDING_NONE,
            seed=0,
            k4_tta=False,
            k4_tta_blend_mode="logits",
            k4_tta_keep_step0=True,
            eval_amp=None,
            window_batch_size=4,
            pad_to_ctx=False,
            on_chart_logits=lambda idx, _c, fin, _m0: recorded.append((idx, fin)),
        )
        self.assertEqual(len(recorded), 1)
        self.assertEqual(recorded[0][1].shape, (6, constants.N_ARROW_CLASSES))


if __name__ == "__main__":
    unittest.main()
