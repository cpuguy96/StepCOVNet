from __future__ import annotations

import unittest

import torch

from stepcovnet.slot48 import constants as ddcl_constants
from stepcovnet.stage1 import constants
from stepcovnet.stage1.models.families import itgpt_v2


class ItgptV2Test(unittest.TestCase):
    def test_public_only_all_exports(self) -> None:
        self.assertTrue(all(not s.startswith("_") for s in itgpt_v2.__all__))
        for sym in itgpt_v2.__all__:
            self.assertTrue(hasattr(itgpt_v2, sym), sym)

    def test_itgpt_v2_forward_and_config(self) -> None:
        mdl = itgpt_v2.ItgptPlacementV2(
            d_model=16,
            n_heads=2,
            n_enc_layers=1,
            cnn_hidden=4,
            dropout_rate=0.0,
            drop_path_rate=0.0,
            cond_dim=8,
            d_skip=4,
            feature_dim=16,
        ).eval()
        inputs = {
            "audio": torch.randn(1, 2, constants.CNN_FRAMES_OUT, 16),
            "bpm": torch.tensor([[140.0]]),
            "difficulty": torch.tensor([[8.0]]),
            "transient": torch.randn(
                1, 2, constants.CNN_FRAMES_OUT, ddcl_constants.TRANSIENT_FEATURE_DIM
            ),
            "beat_mask": torch.ones(1, 2),
        }
        logits, _aux = mdl.forward_with_aux(inputs)
        self.assertEqual(tuple(logits.shape), (1, 2, 48))
        self.assertEqual(mdl.model_config()["arch"], "itgpt_v2")

        with self.assertRaises(ValueError):
            itgpt_v2.ItgptPlacementV2(
                d_model=16,
                n_heads=2,
                n_enc_layers=1,
                d_skip=8,
                chunk_phase_aug_max_shift=-1,
            )

        mdl_sc = itgpt_v2.ItgptPlacementV2(
            d_model=16,
            n_heads=2,
            n_enc_layers=1,
            cnn_hidden=4,
            dropout_rate=0.0,
            drop_path_rate=0.0,
            cond_dim=8,
            d_skip=4,
            feature_dim=16,
            self_cond_prob=1.0,
            self_cond_mask_top_ratio=0.5,
            use_transient_stream=True,
        ).eval()
        self.assertEqual(mdl_sc.model_config()["self_cond_mask_top_ratio"], 0.5)
        inputs_48 = {
            "audio": torch.randn(1, 2, constants.CNN_FRAMES_OUT, 16),
            "bpm": torch.tensor([[140.0]]),
            "difficulty": torch.tensor([[8.0]]),
            "transient": torch.randn(
                1, 2, constants.N_SLOTS, ddcl_constants.TRANSIENT_FEATURE_DIM
            ),
            "beat_mask": torch.ones(1, 2),
        }
        pref = mdl_sc.encode_audio_prefix(inputs_48)
        out_b2, _ = mdl_sc.forward_from_audio_prefix(
            pref, bpm=torch.full((2, 1), 140.0), difficulty=torch.tensor([[4.0], [8.0]])
        )
        self.assertEqual(tuple(out_b2.shape), (2, 2, 48))
        # No transient & no subbeat_skip covers 331->333, 333->336, 441->456
        mdl_min = itgpt_v2.ItgptPlacementV2(
            d_model=16,
            n_heads=2,
            n_enc_layers=1,
            cnn_hidden=4,
            dropout_rate=0.0,
            drop_path_rate=0.0,
            cond_dim=8,
            d_skip=4,
            feature_dim=16,
            use_subbeat_skip=False,
        ).eval()
        pref_min = mdl_min.encode_audio_prefix(
            {
                "audio": torch.randn(1, 2, constants.CNN_FRAMES_OUT, 16),
                "beat_mask": torch.ones(1, 2),
            }
        )
        out_min, _ = mdl_min.forward_from_audio_prefix(
            pref_min,
            bpm=torch.full((2, 1), 140.0),
            difficulty=torch.tensor([[4.0], [8.0]]),
        )
        self.assertEqual(tuple(out_min.shape), (2, 2, 48))


if __name__ == "__main__":
    unittest.main()
