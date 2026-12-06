"""Public-API tests for stepcovnet.selection.evaluation.ddcl_eval_chunks."""

from __future__ import annotations

import unittest

import numpy as np
import torch

from stepcovnet.selection import config, constants, datasets, models
from stepcovnet.selection.evaluation import ddcl_eval_chunks


def _toy_chart(n_steps: int = 5) -> datasets.SelectionChart:
    return datasets.SelectionChart(
        song_key="song_ddcl",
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


class DdclEvalChunksTest(unittest.TestCase):
    def test_public_only_all_exports(self) -> None:
        self.assertTrue(all(not s.startswith("_") for s in ddcl_eval_chunks.__all__))
        for sym in ddcl_eval_chunks.__all__:
            self.assertTrue(hasattr(ddcl_eval_chunks, sym), sym)

    def test_target_steps_and_chunk_helpers(self) -> None:
        exp = config.SelectionExperimentConfig(
            dataset=config.SelectionDatasetConfig(
                training_index_path="idx.json",
                audio_feature_type=constants.AUDIO_TYPE_NONE,
                context_len=8,
                ddcl_target_steps=1,
            ),
            model=config.SelectionModelConfig(
                model_type=constants.MODEL_TYPE_DDCL,
                lstm_units=8,
                lstm_layers=1,
                convlstm_filters=(4, 4),
            ),
            run=config.SelectionRunConfig(),
        )
        dev = torch.device("cpu")
        self.assertGreaterEqual(
            ddcl_eval_chunks.resolve_effective_ddcl_target_steps(0, exp, dev), 1
        )
        self.assertGreaterEqual(
            ddcl_eval_chunks.resolve_ddcl_unfold_anchor_batch_size(dev, 8, 1), 1
        )

        mdl = models.build_selection_model(exp).eval()
        ch = _toy_chart(5)
        payload = ddcl_eval_chunks.build_ddcl_gpu_chart_payload(
            0,
            ch,
            exp,
            modes=(0,),
            device=dev,
            eval_amp=None,
            audio_corruption=constants.GROUNDING_NONE,
            seed=0,
            include_motif_v3=False,
            motif_v3_k=1,
        )
        assert payload is not None
        self.assertGreater(ddcl_eval_chunks.estimate_ddcl_payload_bytes(payload), 0)

        aux_dim = datasets.build_aux_features(ch, exp.dataset).shape[1]
        prev_t = torch.zeros((2, 4), dtype=torch.long)
        aux_t = torch.zeros((2, 4, aux_dim), dtype=torch.float32)
        self.assertGreater(
            ddcl_eval_chunks.estimate_ddcl_device_batch_bytes(prev_t, aux_t, {}), 0
        )

        batch = {
            "prev_tokens": np.zeros((2, 4), dtype=np.int64),
            "aux": np.zeros((2, 4, aux_dim), dtype=np.float32),
        }
        logits = ddcl_eval_chunks.run_ddcl_step_batch(mdl, batch, dev, None)
        self.assertEqual(logits.shape, (2, constants.N_ARROW_CLASSES))


if __name__ == "__main__":
    unittest.main()
