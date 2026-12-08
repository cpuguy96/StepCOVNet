from __future__ import annotations

import unittest

import torch

from stepcovnet.ddcl import constants as ddcl_constants
from stepcovnet.itgpt import constants
from stepcovnet.itgpt.arch_families import axial2d


class Axial2dTest(unittest.TestCase):
    def test_public_only_all_exports(self) -> None:
        self.assertTrue(all(not s.startswith("_") for s in axial2d.__all__))
        for sym in axial2d.__all__:
            self.assertTrue(hasattr(axial2d, sym), sym)

    def test_stage1_axial2d_forward(self) -> None:
        mdl = axial2d.Stage1Axial2DNet(
            d_model=16,
            n_heads=2,
            n_layers=1,
            cnn_hidden=4,
            dropout_rate=0.0,
            drop_path_rate=0.0,
            cond_dim=8,
            d_skip=4,
            gla_chunk_size=2,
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
        self.assertEqual(mdl.model_config()["arch"], "stage1_axial_2d")

    def test_forward_beat_grid_and_shared_bpm_parity(self) -> None:
        torch.manual_seed(7)
        mdl = axial2d.Stage1Axial2DNet(
            d_model=16,
            n_heads=2,
            n_layers=2,
            cnn_hidden=4,
            dropout_rate=0.0,
            drop_path_rate=0.0,
            cond_dim=8,
            d_skip=4,
            gla_chunk_size=2,
            feature_dim=16,
            hold_event_head=True,
            use_transient_stream=True,
            use_acoustic_novelty=True,
        ).eval()
        audio = torch.randn(1, 6, constants.CNN_FRAMES_OUT, 16)
        transient = torch.randn(
            1, 6, constants.CNN_FRAMES_OUT, ddcl_constants.TRANSIENT_FEATURE_DIM
        )
        beat_mask = torch.tensor([[1.0, 1.0, 1.0, 1.0, 0.0, 0.0]])
        bpm_b = torch.full((3, 1), 135.0)
        diff_b = torch.tensor([[2.0], [6.0], [11.0]])

        with torch.inference_mode():
            prefix = mdl.encode_audio_prefix(
                {
                    "audio": audio,
                    "transient": transient,
                    "beat_mask": beat_mask,
                }
            )
            logits_unshared, aux_unshared = mdl.forward_from_audio_prefix(
                prefix, bpm=bpm_b, difficulty=diff_b
            )
            prefix_shared = dict(prefix)
            prefix_shared["_shared_bpm"] = True
            logits_shared, aux_shared = mdl.forward_from_audio_prefix(
                prefix_shared, bpm=bpm_b, difficulty=diff_b
            )
            self.assertLess(
                float((logits_unshared - logits_shared).abs().max().item()), 1e-6
            )
            assert aux_unshared is not None and aux_shared is not None
            self.assertLess(
                float(
                    (
                        aux_unshared["hold_start_logits"]
                        - aux_shared["hold_start_logits"]
                    )
                    .abs()
                    .max()
                    .item()
                ),
                1e-6,
            )

            blk = mdl.blocks[0]
            h_norm = torch.randn(2, 6, constants.CNN_FRAMES_OUT, 16)
            bm = beat_mask.expand(2, 6)
            win_mask = mdl._build_window_attn_mask(bm)
            h_pad = torch.nn.functional.pad(h_norm, (0, 0, 0, 0, 1, 1))
            h_win = torch.cat([h_pad[:, :-2], h_pad[:, 1:-1], h_pad[:, 2:]], dim=2)
            ref = blk.local_grid_attn(
                h_norm.reshape(12, constants.CNN_FRAMES_OUT, 16),
                h_win.reshape(12, 3 * constants.CNN_FRAMES_OUT, 16),
                attn_mask=win_mask,
            )
            fast = blk.local_grid_attn.forward_beat_grid(h_norm, attn_mask=win_mask)
            self.assertLess(float((ref - fast).abs().max().item()), 1e-6)


if __name__ == "__main__":
    unittest.main()
