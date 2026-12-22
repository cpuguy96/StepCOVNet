from __future__ import annotations

import unittest

import torch

from stepcovnet.slot48 import constants as ddcl_constants
from stepcovnet.stage1 import constants
from stepcovnet.stage1.models.families import selective_ssm


class SelectiveSsmTest(unittest.TestCase):
    def test_public_only_all_exports(self) -> None:
        self.assertTrue(all(not s.startswith("_") for s in selective_ssm.__all__))
        for sym in selective_ssm.__all__:
            self.assertTrue(hasattr(selective_ssm, sym), sym)

    def test_stage1_selective_ssm_forward(self) -> None:
        mdl = selective_ssm.Stage1SelectiveSSM(
            d_model=16,
            n_heads=2,
            n_layers=1,
            cnn_hidden=4,
            dropout_rate=0.0,
            drop_path_rate=0.0,
            cond_dim=8,
            d_skip=4,
            ssm_d_state=4,
            ssm_chunk_size=2,
            feature_dim=16,
        ).eval()
        inputs = {
            "audio": torch.randn(1, 4, constants.CNN_FRAMES_OUT, 16),
            "bpm": torch.tensor([[140.0]]),
            "difficulty": torch.tensor([[8.0]]),
            "transient": torch.randn(
                1, 4, constants.CNN_FRAMES_OUT, ddcl_constants.TRANSIENT_FEATURE_DIM
            ),
            "beat_mask": torch.ones(1, 4),
        }
        logits, _aux = mdl.forward_with_aux(inputs)
        self.assertEqual(tuple(logits.shape), (1, 4, 48))
        self.assertEqual(mdl.model_config()["arch"], "stage1_selective_ssm")

        base_kw = {
            "d_model": 16,
            "n_heads": 2,
            "n_layers": 1,
            "d_skip": 8,
            "feature_dim": 16,
        }
        for bad in (
            {"d_model": 2},
            {"n_layers": 0},
            {"drop_path_rate": 1.0},
            {"d_skip": 2},
            {"ssm_d_state": 0},
        ):
            with self.assertRaises(ValueError):
                selective_ssm.Stage1SelectiveSSM(**{**base_kw, **bad})

        mdl_sc = selective_ssm.Stage1SelectiveSSM(
            **base_kw,
            cond_dim=8,
            ssm_d_state=4,
            ssm_chunk_size=2,
            use_transient_stream=True,
            self_cond_prob=1.0,
            self_cond_mask_top_ratio=0.5,
        ).eval()
        self.assertEqual(mdl_sc.model_config()["self_cond_mask_top_ratio"], 0.5)
        pref = mdl_sc.encode_audio_prefix(
            {
                "audio": torch.randn(1, 4, constants.CNN_FRAMES_OUT, 16),
                "transient": torch.randn(
                    1, 4, constants.N_SLOTS, ddcl_constants.TRANSIENT_FEATURE_DIM
                ),
                "beat_mask": torch.ones(1, 4),
            }
        )
        out_b2, _ = mdl_sc.forward_from_audio_prefix(
            pref, bpm=torch.full((2, 1), 140.0), difficulty=torch.tensor([[4.0], [8.0]])
        )
        self.assertEqual(tuple(out_b2.shape), (2, 4, 48))
        # No subbeat_skip & self_cond_mask_top_ratio=0.0 covers 400->415, 486->488
        mdl_no_skip = selective_ssm.Stage1SelectiveSSM(
            **base_kw,
            cond_dim=8,
            ssm_d_state=4,
            ssm_chunk_size=2,
            use_subbeat_skip=False,
            self_cond_prob=0.5,
        ).eval()
        self.assertEqual(mdl_no_skip.model_config()["self_cond_prob"], 0.5)
        out_ns, _ = mdl_no_skip.forward_with_aux(
            {
                "audio": torch.randn(1, 4, constants.CNN_FRAMES_OUT, 16),
                "bpm": torch.tensor([[140.0]]),
                "difficulty": torch.tensor([[8.0]]),
            }
        )
        self.assertEqual(tuple(out_ns.shape), (1, 4, 48))


if __name__ == "__main__":
    unittest.main()
