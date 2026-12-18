from __future__ import annotations

import unittest

import numpy as np
import torch

from stepcovnet.stacking.ensemble import cand_features
from stepcovnet.stage2 import constants, datasets


def _toy_chart(n_steps: int = 4) -> datasets.SelectionChart:
    return datasets.SelectionChart(
        song_key="s_cf",
        difficulty="Challenge",
        meter=10,
        bpm=140.0,
        density=4.0,
        times_sec=np.linspace(0.0, 0.8, n_steps, dtype=np.float64),
        beats=np.linspace(0.0, 1.5, n_steps, dtype=np.float64),
        arrow_codes=np.ones((n_steps,), dtype=np.int64),
        delta_beat_prev=np.full((n_steps,), 0.5, dtype=np.float32),
        delta_beat_next=np.full((n_steps,), 0.5, dtype=np.float32),
        beat_phase=np.zeros((n_steps,), dtype=np.float32),
        hold_states=np.zeros((n_steps, 4), dtype=np.float32),
        audio_path="",
    )


class CandFeaturesTest(unittest.TestCase):
    def test_public_only_all_exports(self) -> None:
        self.assertTrue(all(not s.startswith("_") for s in cand_features.__all__))
        for sym in cand_features.__all__:
            self.assertTrue(hasattr(cand_features, sym), sym)

    def test_stacker_module_and_feature_builders(self) -> None:
        net = cand_features.CandTopKStacker(4, use_mlp=True, mlp_hidden=8)
        base_lp = torch.zeros((2, 4), dtype=torch.float32)
        xf = torch.randn((2, 4, 4), dtype=torch.float32)
        self.assertEqual(tuple(net(base_lp, xf).shape), (2, 4))

        ch = _toy_chart(n_steps=4)
        logits = np.zeros((4, constants.N_ARROW_CLASSES), dtype=np.float32)
        x_cand, top_idx, base_lp_all, gt_k, has_gt = (
            cand_features.build_top16_cand_features(
                [ch],
                [logits],
                [[logits, logits]],
                top_k=8,
                model_families=["ddcl", "itgpt"],
            )
        )
        self.assertEqual(x_cand.shape[:2], (4, 8))
        self.assertEqual(top_idx.shape, (4, 8))
        self.assertEqual(base_lp_all.shape, (4, constants.N_ARROW_CLASSES))
        self.assertEqual(gt_k.shape, (4,))
        self.assertEqual(has_gt.shape, (4,))

        step_ctx = cand_features.build_cand_seq_step_context(
            [ch], x_cand, [[logits, logits]], model_families=["ddcl", "itgpt"]
        )
        self.assertEqual(step_ctx.shape[0], 4)

    def test_build_top16_cand_features_supports_full_vocab_top_k(self) -> None:
        ch = _toy_chart(n_steps=4)
        logits = np.zeros((4, constants.N_ARROW_CLASSES), dtype=np.float32)
        logits[:, 1] = 2.0
        x_cand, top_idx, _, gt_k, has_gt = cand_features.build_top16_cand_features(
            [ch],
            [logits],
            [[logits, logits]],
            top_k=constants.N_ARROW_CLASSES,
        )
        self.assertEqual(x_cand.shape[:2], (4, constants.N_ARROW_CLASSES))
        self.assertEqual(top_idx.shape, (4, constants.N_ARROW_CLASSES))
        self.assertTrue(np.all(has_gt))
        self.assertTrue(np.all(gt_k == 0))


if __name__ == "__main__":
    unittest.main()
