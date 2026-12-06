"""Public-API tests for stepcovnet.selection.evaluation.ensemble_member."""

from __future__ import annotations

import unittest

import numpy as np
import torch

from stepcovnet.selection import config, constants, datasets, hold_state, models
from stepcovnet.selection.evaluation import ensemble_member


def _toy_chart(n_steps: int = 4) -> datasets.SelectionChart:
    return datasets.SelectionChart(
        song_key="song_mem",
        difficulty="Hard",
        meter=8,
        bpm=132.0,
        density=3.0,
        times_sec=np.linspace(0.0, 0.8, n_steps, dtype=np.float64),
        beats=np.linspace(0.0, 1.5, n_steps, dtype=np.float64),
        arrow_codes=np.ones((n_steps,), dtype=np.int64),
        delta_beat_prev=np.full((n_steps,), 0.5, dtype=np.float32),
        delta_beat_next=np.full((n_steps,), 0.5, dtype=np.float32),
        beat_phase=np.zeros((n_steps,), dtype=np.float32),
        hold_states=np.zeros((n_steps, 4), dtype=np.float32),
        audio_path="",
    )


class EnsembleMemberTest(unittest.TestCase):
    def test_public_only_all_exports(self) -> None:
        self.assertTrue(all(not s.startswith("_") for s in ensemble_member.__all__))
        for sym in ensemble_member.__all__:
            self.assertTrue(hasattr(ensemble_member, sym), sym)

    def test_init_and_step_member_logits(self) -> None:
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
        ch = _toy_chart(4)
        dev = torch.device("cpu")

        proxy = ensemble_member.make_single_freerun_proxy(
            ch, np.zeros((4, 2), dtype=np.float32), None, ddcl_future_rhythm=None
        )
        self.assertEqual(proxy.n_steps, 4)

        state = ensemble_member.init_ensemble_member_state(mdl, exp, ch, device=dev)
        self.assertIsNone(
            ensemble_member.precompute_biaudio_context(
                mdl,
                exp.model,
                exp.dataset,
                state.aux_base,
                None,
                step_audio=None,
                n_steps=4,
                device=dev,
            )
        )
        logits = ensemble_member.step_ensemble_member_logits(
            state,
            0,
            generated=[],
            holding=np.zeros(4, dtype=bool),
            last_active_beat=np.zeros(4, dtype=np.float64),
            has_active=np.zeros(4, dtype=bool),
            device=dev,
            foot_state=hold_state.FootStanceState(),
        )
        self.assertEqual(logits.shape, (constants.N_ARROW_CLASSES,))


if __name__ == "__main__":
    unittest.main()
