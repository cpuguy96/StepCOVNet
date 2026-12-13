from __future__ import annotations

import unittest

import torch

from stepcovnet.stage2.models.baselines import itgpt_attention


class SelectionModelsItgptAttentionTest(unittest.TestCase):
    def test_tpu_or_sdpa_and_t5_relative_position_bucket(self) -> None:
        q = torch.randn(2, 2, 5, 4)
        k = torch.randn(2, 2, 5, 4)
        v = torch.randn(2, 2, 5, 4)
        out = itgpt_attention._tpu_or_sdpa_attention(
            q, k, v, attn_mask=None, dropout_p=0.0, training=False, is_causal=True
        )
        self.assertEqual(out.shape, (2, 2, 5, 4))

        mask = torch.ones(2, 1, 5, 5, dtype=torch.bool)
        mask[:, :, :, -1] = False
        out_m = itgpt_attention._tpu_or_sdpa_attention(
            q, k, v, attn_mask=mask, dropout_p=0.0, training=False, is_causal=False
        )
        self.assertEqual(out_m.shape, (2, 2, 5, 4))

        rel = torch.arange(-4, 5).unsqueeze(0)
        buckets = itgpt_attention._t5_relative_position_bucket(
            rel, num_buckets=8, max_distance=16
        )
        self.assertEqual(buckets.shape, (1, 9))
        self.assertTrue(torch.all((buckets >= 0) & (buckets < 16)))

    def test_cross_attention_block_full_vs_kv_cached_step_parity(self) -> None:
        torch.manual_seed(2)
        blk = itgpt_attention._CrossAttentionBlock(
            d_model=8,
            n_heads=2,
            dropout=0.0,
            use_rel_pos_bias=True,
            max_len=12,
            num_buckets=8,
        )
        blk.eval()
        queries = torch.randn(2, 5, 8)
        memory = torch.randn(2, 5, 8)
        mem_mask = torch.tensor(
            [[True, True, True, True, False], [True, True, True, False, False]]
        ).view(2, 1, 1, 5)

        full = blk(queries, memory, memory_mask=mem_mask)
        kv = blk.precompute_kv(memory)
        rel_tbl = blk.precompute_rel_bias_table(
            5, 5, device=queries.device, dtype=queries.dtype
        )
        k_arange = torch.arange(5, device=queries.device)
        steps = [
            blk.forward_step(
                queries[:, t : t + 1],
                kv,
                pos_idx=t,
                memory_mask=mem_mask,
                rel_bias_table=rel_tbl,
                k_arange=k_arange,
                max_q_len=5,
            )
            for t in range(5)
        ]
        torch.testing.assert_close(torch.cat(steps, dim=1), full, atol=1e-5, rtol=1e-5)


if __name__ == "__main__":
    unittest.main()
