from __future__ import annotations

import unittest

import torch

from stepcovnet.stage2.models.families.gla import blocks, layers


class SelectionGlaBlocksTest(unittest.TestCase):
    def test_local_causal_attention_and_blocks_step_parity(self) -> None:
        torch.manual_seed(21)
        local = blocks._LocalCausalAttention(
            d_model=16, n_heads=4, window_size=4, dropout=0.0
        ).eval()
        x = torch.randn(2, 7, 16)
        full = local(x)
        self.assertEqual(full.shape, (2, 7, 16))

        kv = local.init_static_kv(2, device=x.device, dtype=x.dtype)
        steps = []
        for t in range(7):
            y_t, kv = local.forward_step(x[:, t : t + 1], kv, pos_idx=t)
            steps.append(y_t)
        torch.testing.assert_close(torch.cat(steps, dim=1), full, atol=1e-5, rtol=1e-5)

        hyb_blk = blocks._CausalHybridBlock(
            16,
            layers.ChunkedGatedLinearAttention(16, 4, chunk_size=4, dropout=0.0),
            dropout=0.0,
            use_film=True,
            ff_mult=2,
        ).eval()
        cond = torch.randn(2, 7, 16)
        y_hyb = hyb_blk(x, cond)
        st = None
        h_steps = []
        for t in range(7):
            ht, st = hyb_blk.forward_step(x[:, t : t + 1], cond[:, t : t + 1], st)
            h_steps.append(ht)
        torch.testing.assert_close(
            torch.cat(h_steps, dim=1), y_hyb, atol=1e-4, rtol=1e-4
        )

        wrap = blocks.LocalCausalAttentionBlock(
            16, 4, window_size=4, dropout=0.0, ff_mult=2
        ).eval()
        self.assertEqual(wrap(x, cond).shape, (2, 7, 16))

    def test_perm_tables_and_k4_hybrid_block(self) -> None:
        self.assertEqual(blocks._resolve_divisor_heads(8, 12), 6)
        self.assertEqual(blocks._resolve_divisor_heads(4, 16), 4)

        aux_perm = blocks.build_aux_k4_perm_table(
            64,
            hold_state_slice=(4, 8),
            panel_recency_slice=(8, 12),
            motif_slice=(12, 47),
            foot_stance_slice=(47, 58),
        )
        self.assertEqual(aux_perm.shape, (4, 64))
        self.assertTrue(torch.equal(aux_perm[0], torch.arange(64)))
        # Klein-4 involution check: perm[g][perm[g]] == identity for g=1,2,3.
        for g in (1, 2, 3):
            self.assertTrue(torch.equal(aux_perm[g][aux_perm[g]], torch.arange(64)))

        cand_perm = blocks.build_cand_k4_perm_table(16)
        self.assertEqual(cand_perm.shape, (4, 16))

        k4_blk = blocks._K4HybridBlock(
            stream_dim=8,
            mixer=layers.ChunkedGatedLinearAttention(8, 2, chunk_size=4, dropout=0.0),
            dropout=0.0,
            use_film=True,
            ff_mult=2,
        ).eval()
        xs = torch.randn(2, 5, 4, 8)
        cs = torch.randn(2, 5, 4, 8)
        full = k4_blk(xs, cs)
        self.assertEqual(full.shape, (2, 5, 4, 8))
        st = None
        k4_steps = []
        for t in range(5):
            yt, st = k4_blk.forward_step(
                xs[:, t : t + 1], cs[:, t : t + 1], st, pos_idx=t
            )
            k4_steps.append(yt)
        torch.testing.assert_close(
            torch.cat(k4_steps, dim=1), full, atol=1e-4, rtol=1e-4
        )

    def test_local_causal_attention_dynamic_kv_non_mult8_head_dim_parity(self) -> None:
        torch.manual_seed(23)
        local = blocks._LocalCausalAttention(
            d_model=20, n_heads=4, window_size=3, dropout=0.0
        ).eval()
        x = torch.randn(2, 6, 20)
        full = local(x)
        kv = None
        steps = []
        for t in range(6):
            y_t, kv = local.forward_step(x[:, t : t + 1], kv, pos_idx=t)
            steps.append(y_t)
        torch.testing.assert_close(torch.cat(steps, dim=1), full, atol=1e-5, rtol=1e-5)

        with self.assertRaises(ValueError):
            blocks._LocalCausalAttention(d_model=15, n_heads=4)
        self.assertEqual(local(torch.empty(2, 0, 16)).shape, (2, 0, 16))
        k4_blk_empty = blocks._K4HybridBlock(
            stream_dim=8,
            mixer=layers.ChunkedGatedLinearAttention(8, 2, chunk_size=4, dropout=0.0),
            dropout=0.0,
        ).eval()
        self.assertEqual(k4_blk_empty(torch.empty(2, 0, 4, 8)).shape, (2, 0, 4, 8))


if __name__ == "__main__":
    unittest.main()
