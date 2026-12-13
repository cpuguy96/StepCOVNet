from __future__ import annotations

import unittest

import torch

from stepcovnet.stage2.models.baselines import ddcl_branches


class SelectionModelsDdclBranchesTest(unittest.TestCase):
    def test_mel_cnn_mert_future_rhythm_and_biaudio_branches(self) -> None:
        torch.manual_seed(6)
        mel_b = ddcl_branches._DdclStepMelBranch(filters=(2, 4))
        self.assertEqual(mel_b(torch.randn(2, 3, 7, 80, 3)).shape[0], 2)

        cnn_b = ddcl_branches._DdclStepCnnEncoder(out_channels=(4, 8))
        self.assertEqual(cnn_b(torch.randn(2, 7, 80, 3)).shape[0], 2)

        mert_b = ddcl_branches._DdclStepMertBranch(
            feature_dim=8, hidden_dim=8, dropout=0.0
        )
        mert_b.eval()
        self.assertEqual(mert_b(torch.randn(2, 3, 2, 8)).shape, (2, 8))
        self.assertEqual(mert_b(torch.randn(2, 3, 5, 8)).shape, (2, 8))

        rhy_b = ddcl_branches._DdclFutureRhythmBranch(
            in_dim=3, hidden_dim=8, dropout=0.0
        )
        self.assertEqual(rhy_b(torch.randn(2, 3, 3)).shape, (2, 8))

        bi = ddcl_branches.BidirectionalAudioRhythmEncoder(
            audio_aux_dim=4,
            d_model=16,
            n_heads=2,
            n_layers=1,
            dropout=0.0,
            context_len=12,
            extra_feat_dim=6,
        )
        bi.eval()
        y_bi = bi(
            torch.rand(2, 5, 4),
            extra_audio_feat=torch.randn(2, 5, 6),
            valid_mask=torch.tensor(
                [[True, True, True, True, False], [True, True, False, False, False]]
            ),
        )
        self.assertEqual(y_bi.shape, (2, 5, 16))

        # Test _precompute_ddcl_audio_features against direct forward_branches mock.
        class _MiniDdclMod(torch.nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.cnn_encoder = None
                self.past_branch = ddcl_branches._DdclStepMertBranch(8, 8, 0.0)
                self.future_branch = ddcl_branches._DdclStepMertBranch(8, 8, 0.0)
                self.future_rhythm_branch = ddcl_branches._DdclFutureRhythmBranch(
                    3, 8, 0.0
                )

        mod = _MiniDdclMod()
        feats = ddcl_branches._precompute_ddcl_audio_features(
            mod,
            past_audio_seq=torch.randn(1, 6, 4, 2, 8),
            future_audio_seq=torch.randn(1, 6, 4, 2, 8),
            future_rhythm_seq=torch.randn(1, 6, 4, 3),
            step_dtype=torch.float32,
            chunk_size=2,
        )
        self.assertEqual(feats["past_feat"].shape, (1, 6, 8))
        self.assertEqual(feats["future_feat"].shape, (1, 6, 8))
        self.assertEqual(feats["rhythm_feat"].shape, (1, 6, 8))


if __name__ == "__main__":
    unittest.main()
