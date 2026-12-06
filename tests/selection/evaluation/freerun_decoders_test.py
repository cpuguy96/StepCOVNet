"""Public-API tests for stepcovnet.selection.evaluation.freerun_decoders."""

from __future__ import annotations

import unittest

import numpy as np
import torch

from stepcovnet.selection import config, constants, datasets, models
from stepcovnet.selection.evaluation import freerun_decoders, freerun_state


def _toy_chart(n_steps: int = 4) -> datasets.SelectionChart:
    return datasets.SelectionChart(
        song_key="song_dec",
        difficulty="Hard",
        meter=8,
        bpm=130.0,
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


class FreerunDecodersTest(unittest.TestCase):
    def test_public_only_all_exports(self) -> None:
        self.assertTrue(all(not s.startswith("_") for s in freerun_decoders.__all__))
        for sym in freerun_decoders.__all__:
            self.assertTrue(hasattr(freerun_decoders, sym), sym)

    def test_ddc_ddcl_and_itgpt_batch_decoders(self) -> None:
        dev = torch.device("cpu")
        ds = config.SelectionDatasetConfig(
            training_index_path="idx.json",
            audio_feature_type=constants.AUDIO_TYPE_NONE,
            context_len=6,
        )
        specs = [
            (
                config.SelectionModelConfig(
                    model_type=constants.MODEL_TYPE_DDC,
                    lstm_units=8,
                    lstm_layers=1,
                ),
                freerun_decoders.decode_freerun_ddc_batch,
                {"use_ddc_step_mert": False},
            ),
            (
                config.SelectionModelConfig(
                    model_type=constants.MODEL_TYPE_DDCL,
                    lstm_units=8,
                    lstm_layers=1,
                    convlstm_filters=(4, 4),
                ),
                freerun_decoders.decode_freerun_ddcl_batch,
                {},
            ),
            (
                config.SelectionModelConfig(
                    model_type=constants.MODEL_TYPE_ITGPT,
                    d_model=16,
                    n_heads=2,
                    n_audio_layers=1,
                    n_pre_cross_layers=1,
                    n_cross_layers=1,
                    n_post_cross_layers=1,
                ),
                freerun_decoders.decode_freerun_itgpt_batch,
                {"use_step_audio": False},
            ),
        ]
        for mc, fn, extra in specs:
            exp = config.SelectionExperimentConfig(
                dataset=ds, model=mc, run=config.SelectionRunConfig()
            )
            mdl = models.build_selection_model(exp).eval()
            ch = _toy_chart(4)
            st = freerun_state.prepare_freerun_chart_state(
                0,
                ch,
                ds,
                mc,
                use_step_audio=False,
                use_ddc_step_mert=False,
                include_motif_v3=False,
                motif_v3_k=1,
                cand_slots=1,
                cand_dim=1,
                seed=7,
                exact_seed=None,
                note_kind_rate_control=False,
            )
            fn(
                mdl,
                [st],
                ds,
                mc,
                device=dev,
                amp_dtype=None,
                include_motif_v3=False,
                greedy=True,
                temperature=1.0,
                top_p=0.9,
                kind_preserving_top_p=True,
                hold_start_bias=0.0,
                enforce_validity=True,
                repetition_penalty_base=1.0,
                hold_chain_penalty=0.0,
                crossover_penalty=0.0,
                doublestep_penalty=0.0,
                freerun_cache_mode="auto",
                **extra,
            )
            self.assertEqual(len(st.generated), 4)


if __name__ == "__main__":
    unittest.main()
