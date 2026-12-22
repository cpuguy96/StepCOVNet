from __future__ import annotations

import unittest

import torch

from stepcovnet.stage2.models.baselines import itgpt_audio


class SelectionModelsItgptAudioTest(unittest.TestCase):
    def test_cosine_rvq_train_eval_and_attention_pool(self) -> None:
        torch.manual_seed(4)
        rvq = itgpt_audio.CosineResidualVectorQuantizer(
            dim=8, num_quantizers=2, codebook_size=4, commitment_weight=0.25
        )
        x = torch.randn(6, 8)
        rvq.train()
        q_tr, loss_tr = rvq(x)
        self.assertEqual(q_tr.shape, x.shape)
        self.assertGreaterEqual(float(loss_tr.item()), 0.0)

        rvq.eval()
        q_ev, loss_ev = rvq(x)
        self.assertEqual(q_ev.shape, x.shape)
        self.assertGreaterEqual(float(loss_ev.item()), 0.0)

        pool = itgpt_audio._AttentionPool(8, 8)
        self.assertEqual(pool(torch.randn(3, 5, 8)).shape, (3, 8))

    def test_itgpt_audio_encoder_mert_and_mel_and_attack_sustain(self) -> None:
        torch.manual_seed(5)
        enc_mert = itgpt_audio.ItgptSelectionAudioEncoder(
            audio_feature_type="mert",
            d_model=8,
            audio_radius=2,
            cnn_hidden=8,
            n_heads=2,
            dropout=0.0,
            audio_dropout=0.0,
            use_rvq=True,
            rvq_num_quantizers=2,
            rvq_codebook_size=4,
            mert_dim=8,
        )
        enc_mert.eval()
        y_mert, vq_mert = enc_mert(torch.randn(2, 4, 5, 8))
        self.assertEqual(y_mert.shape, (2, 4, 8))
        self.assertGreaterEqual(float(vq_mert.item()), 0.0)

        enc_as = itgpt_audio.ItgptSelectionAudioEncoder(
            audio_feature_type="mert",
            d_model=8,
            audio_radius=2,
            cnn_hidden=8,
            n_heads=2,
            dropout=0.0,
            audio_dropout=0.0,
            use_rvq=False,
            use_mert_attack_sustain=True,
            mert_dim=8,
        )
        y_as, vq_as = enc_as(torch.randn(2, 4, 2, 8))
        self.assertEqual(y_as.shape, (2, 4, 8))
        self.assertEqual(float(vq_as.item()), 0.0)

        enc_mel = itgpt_audio.ItgptSelectionAudioEncoder(
            audio_feature_type="mel",
            d_model=8,
            audio_radius=7,
            cnn_hidden=8,
            n_heads=2,
            dropout=0.0,
            audio_dropout=0.0,
            use_rvq=False,
            use_small_audio_encoder=True,
        )
        y_mel, _ = enc_mel(torch.randn(2, 3, 15, 80, 3))
        self.assertEqual(y_mel.shape, (2, 3, 8))

        enc_full_mel = itgpt_audio.ItgptSelectionAudioEncoder(
            audio_feature_type="mel",
            d_model=64,
            audio_radius=7,
            cnn_hidden=16,
            n_heads=3,
            dropout=0.0,
            audio_dropout=0.0,
            use_rvq=True,
            rvq_num_quantizers=2,
            rvq_codebook_size=4,
            use_small_audio_encoder=False,
        )
        y_full, vq_full = enc_full_mel(torch.randn(1, 2, 15, 80, 3))
        self.assertEqual(y_full.shape, (1, 2, 64))
        self.assertGreaterEqual(float(vq_full.item()), 0.0)

        enc_full_mel_norvq = itgpt_audio.ItgptSelectionAudioEncoder(
            audio_feature_type="mel",
            d_model=100,
            audio_radius=7,
            cnn_hidden=16,
            n_heads=3,
            dropout=0.0,
            audio_dropout=0.0,
            use_rvq=False,
            use_small_audio_encoder=False,
        )
        y_nr, vq_nr = enc_full_mel_norvq(torch.randn(1, 2, 15, 80, 3))
        self.assertEqual(y_nr.shape, (1, 2, 100))
        self.assertEqual(float(vq_nr.item()), 0.0)

        enc_none = itgpt_audio.ItgptSelectionAudioEncoder(
            audio_feature_type="none",
            d_model=8,
            audio_radius=2,
            cnn_hidden=8,
            n_heads=2,
            dropout=0.0,
            audio_dropout=0.0,
            use_rvq=False,
        )
        self.assertIsNotNone(enc_none.out_proj)


if __name__ == "__main__":
    unittest.main()
