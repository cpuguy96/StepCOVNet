from __future__ import annotations

import unittest

import torch

from stepcovnet.stage2.models.baselines import itgpt_blocks


class SelectionModelsItgptBlocksTest(unittest.TestCase):
    def test_bucketed_aux_encoder_film_and_transformer_kv_cache_parity(self) -> None:
        torch.manual_seed(3)
        aux_enc = itgpt_blocks._BucketedAuxEncoder(aux_dim=6, d_model=8, dropout=0.0)
        aux_enc.eval()
        aux = torch.rand(2, 5, 6)
        aux_emb = aux_enc(aux)
        self.assertEqual(aux_emb.shape, (2, 5, 8))

        aux_2col = itgpt_blocks._BucketedAuxEncoder(aux_dim=2, d_model=8, dropout=0.0)
        self.assertEqual(aux_2col(aux[:, :, :2]).shape, (2, 5, 8))

        blk = itgpt_blocks._FiLMTransformerBlock(
            d_model=8,
            n_heads=2,
            dropout=0.0,
            is_causal=True,
            use_film=True,
            max_len=10,
            num_buckets=8,
        )
        blk.eval()
        x = torch.randn(2, 5, 8)
        cond = torch.randn(2, 5, 8)
        full = blk(x, cond)
        self.assertEqual(full.shape, (2, 5, 8))

        kv_cache = blk.init_static_kv(2, 10, device=x.device, dtype=x.dtype)
        outs = []
        for t in range(5):
            y_t, kv_cache = blk.forward_step(
                x[:, t : t + 1],
                cond[:, t : t + 1],
                kv_cache,
                pos_idx=t,
                max_cache_len=10,
            )
            outs.append(y_t)
        torch.testing.assert_close(torch.cat(outs, dim=1), full, atol=1e-5, rtol=1e-5)

        aux_1col = itgpt_blocks._BucketedAuxEncoder(aux_dim=1, d_model=8, dropout=0.0)
        self.assertEqual(aux_1col(aux[:, :, :1]).shape, (2, 5, 8))

        from unittest import mock

        with mock.patch.object(
            torch.compiler, "is_compiling", return_value=True, autospec=True
        ):
            comp_full = blk(x, cond)
            self.assertEqual(comp_full.shape, (2, 5, 8))


if __name__ == "__main__":
    unittest.main()
