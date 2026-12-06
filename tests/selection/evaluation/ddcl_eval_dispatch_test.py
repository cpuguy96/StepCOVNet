"""Public-API tests for stepcovnet.selection.evaluation.ddcl_eval_dispatch."""

from __future__ import annotations

import unittest

import numpy as np
import torch

from stepcovnet.selection import config, constants, datasets, models
from stepcovnet.selection.evaluation import ddcl_eval_dispatch


def _toy_chart(n_steps: int = 5) -> datasets.SelectionChart:
    return datasets.SelectionChart(
        song_key="song_disp",
        difficulty="Hard",
        meter=8,
        bpm=128.0,
        density=3.0,
        times_sec=np.linspace(0.0, 1.0, n_steps, dtype=np.float64),
        beats=np.linspace(0.0, 2.0, n_steps, dtype=np.float64),
        arrow_codes=np.full((n_steps,), 4, dtype=np.int64),
        delta_beat_prev=np.full((n_steps,), 0.5, dtype=np.float32),
        delta_beat_next=np.full((n_steps,), 0.5, dtype=np.float32),
        beat_phase=np.zeros((n_steps,), dtype=np.float32),
        hold_states=np.zeros((n_steps, 4), dtype=np.float32),
        audio_path="",
    )


class DdclEvalDispatchTest(unittest.TestCase):
    def test_public_only_all_exports(self) -> None:
        self.assertTrue(all(not s.startswith("_") for s in ddcl_eval_dispatch.__all__))
        for sym in ddcl_eval_dispatch.__all__:
            self.assertTrue(hasattr(ddcl_eval_dispatch, sym), sym)

    def test_flattened_and_unfolded_dispatch(self) -> None:
        exp = config.SelectionExperimentConfig(
            dataset=config.SelectionDatasetConfig(
                training_index_path="idx.json",
                audio_feature_type=constants.AUDIO_TYPE_NONE,
                context_len=8,
                ddcl_target_steps=4,
            ),
            model=config.SelectionModelConfig(
                model_type=constants.MODEL_TYPE_DDCL,
                lstm_units=8,
                lstm_layers=1,
                convlstm_filters=(4, 4),
            ),
            run=config.SelectionRunConfig(),
        )
        mdl = models.build_selection_model(exp).eval()
        dev = torch.device("cpu")
        charts = [(0, _toy_chart(5)), (1, _toy_chart(6))]

        out_flat: dict[int, np.ndarray] = {}
        ddcl_eval_dispatch.dispatch_ddcl_charts_flattened(
            mdl,
            charts,
            exp,
            device=dev,
            audio_corruption=constants.GROUNDING_NONE,
            seed=0,
            k4_tta=False,
            k4_tta_blend_mode="logits",
            k4_tta_keep_step0=True,
            eval_amp=None,
            ddcl_batch_size=8,
            on_chart_logits=lambda idx, _c, fin, _m0: out_flat.__setitem__(idx, fin),
            use_tpu=False,
            ddcl_target_steps=4,
        )
        self.assertEqual(set(out_flat.keys()), {0, 1})
        self.assertEqual(out_flat[0].shape, (5, constants.N_ARROW_CLASSES))
        self.assertEqual(out_flat[1].shape, (6, constants.N_ARROW_CLASSES))


if __name__ == "__main__":
    unittest.main()
