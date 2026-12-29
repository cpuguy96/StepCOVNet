from __future__ import annotations

import unittest
from unittest import mock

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

    def test_local_causal_attention_tpu_block128_and_vm_flat_parity(self) -> None:
        torch.manual_seed(29)
        for window_size, seq_len in ((32, 140), (64, 129), (32, 256)):
            local = blocks._LocalCausalAttention(
                d_model=16, n_heads=4, window_size=window_size, dropout=0.0
            ).eval()
            x = torch.randn(2, seq_len, 16)
            vm = torch.ones((2, seq_len), dtype=torch.bool)
            vm[0, :5] = False
            vm[1, -10:] = False
            ref_masked = local(x, valid_mask=vm)
            ref_unmasked = local(x)
            with torch.amp.autocast("cpu", dtype=torch.bfloat16):
                ref_bf16 = local(x, valid_mask=vm)

            with mock.patch.object(
                blocks.runtime, "is_tpu_device", return_value=True, autospec=True
            ):
                tpu_masked = local(x, valid_mask=vm)
                tpu_unmasked = local(x)
                with torch.amp.autocast("cpu", dtype=torch.bfloat16):
                    tpu_bf16 = local(x, valid_mask=vm)

            torch.testing.assert_close(tpu_masked, ref_masked, atol=1e-5, rtol=1e-5)
            torch.testing.assert_close(tpu_unmasked, ref_unmasked, atol=1e-5, rtol=1e-5)
            torch.testing.assert_close(tpu_bf16, ref_bf16, atol=1e-2, rtol=1e-2)

        # Cover valid_mask_flat fast path in _K4HybridBlock.forward.
        k4_blk = blocks._K4HybridBlock(
            stream_dim=8,
            mixer=layers.ChunkedGatedLinearAttention(8, 2, chunk_size=4, dropout=0.0),
            dropout=0.0,
        ).eval()
        xs = torch.randn(2, 8, 4, 8)
        vm_s = torch.ones((2, 8), dtype=torch.bool)
        vm_s[0, -2:] = False
        vm_flat = vm_s.unsqueeze(1).expand(2, 4, 8).reshape(8, 8)
        torch.testing.assert_close(
            k4_blk(xs, valid_mask=vm_s),
            k4_blk(xs, valid_mask=vm_s, valid_mask_flat=vm_flat),
            atol=1e-6,
            rtol=1e-6,
        )

    def test_local_causal_attention_4d_sdpa_dispatch_and_pad_r_branches(self) -> None:
        torch.manual_seed(43)
        seen_shapes: list[tuple[int, ...]] = []
        orig_sdpa = torch.nn.functional.scaled_dot_product_attention

        def _spy_sdpa(*args: object, **kwargs: object) -> torch.Tensor:
            q_arg = args[0]
            self.assertIsInstance(q_arg, torch.Tensor)
            if isinstance(q_arg, torch.Tensor):
                seen_shapes.append(tuple(q_arg.shape))
            return orig_sdpa(*args, **kwargs)  # type: ignore[arg-type]

        # Cover seq_len > 2*w with pad_r==0, pad_r>0 (unmasked), and valid_mask!=None.
        w = 8
        local = blocks._LocalCausalAttention(
            d_model=16, n_heads=4, window_size=w, dropout=0.0
        ).eval()
        for seq_len, use_vm in ((24, False), (27, False), (27, True), (24, True)):
            seen_shapes.clear()
            x = torch.randn(2, seq_len, 16, requires_grad=True)
            x_ref = x.detach().clone().requires_grad_(True)
            vm = None
            if use_vm:
                vm = torch.ones((2, seq_len), dtype=torch.bool)
                vm[0, :3] = False
                vm[1, -5:] = False

            with mock.patch.object(
                torch.nn.functional,
                "scaled_dot_product_attention",
                side_effect=_spy_sdpa,
                autospec=True,
            ):
                y = local(x, valid_mask=vm)
            n_chunks = (seq_len + w - 1) // w
            self.assertEqual(seen_shapes, [(2 * n_chunks, 4, w, 4)])

            # Explicit dense O(L^2) sliding-window SDPA reference for fwd+bwd parity.
            q_r, k_r, v_r = (
                local.qkv(x_ref)
                .view(2, seq_len, 3, local.n_heads, local.head_dim)
                .permute(2, 0, 3, 1, 4)
            )
            idx = torch.arange(seq_len)
            diff = idx[:, None] - idx[None, :]
            keep = (diff >= 0) & (diff < w)
            if vm is not None:
                diag = torch.eye(seq_len, dtype=torch.bool).view(1, 1, seq_len, seq_len)
                dense_mask = (
                    keep.view(1, 1, seq_len, seq_len) & vm.view(2, 1, 1, seq_len)
                ) | (diag & (~vm.view(2, 1, seq_len, 1)))
            else:
                dense_mask = keep
            out_r = orig_sdpa(q_r, k_r, v_r, attn_mask=dense_mask, dropout_p=0.0)
            y_ref = local.out_drop(
                local.out_proj(out_r.transpose(1, 2).reshape(2, seq_len, 16))
            )

            torch.testing.assert_close(y, y_ref, atol=1e-5, rtol=1e-5)
            grad_out = torch.randn_like(y)
            (y * grad_out).sum().backward()
            (y_ref * grad_out).sum().backward()
            assert x.grad is not None and x_ref.grad is not None
            self.assertTrue(torch.isfinite(x.grad).all())
            torch.testing.assert_close(x.grad, x_ref.grad, atol=1e-5, rtol=1e-5)

        # Verify training dropout path executes cleanly through 4D SDPA.
        local_drop = blocks._LocalCausalAttention(
            d_model=16, n_heads=4, window_size=w, dropout=0.1
        ).train()
        y_drop = local_drop(torch.randn(2, 27, 16))
        self.assertEqual(y_drop.shape, (2, 27, 16))
        self.assertTrue(torch.isfinite(y_drop).all())


if __name__ == "__main__":
    unittest.main()
