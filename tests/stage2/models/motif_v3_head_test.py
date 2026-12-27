from __future__ import annotations

import unittest

import torch

from stepcovnet.stage2.models import motif_v3_head


class SelectionModelsMotifV3HeadTest(unittest.TestCase):
    def test_forward_with_attention_and_pointer_copy_and_all_masked(self) -> None:
        torch.manual_seed(0)
        head = motif_v3_head.MotifV3CandidateHead(
            hidden_dim=8,
            cand_dim=10,
            v3_dim=8,
            n_heads=2,
            dropout=0.0,
            use_attention=True,
            use_pointer_copy=True,
        )
        head.eval()
        h = torch.randn(2, 4, 8)
        cand_feats = torch.randn(2, 4, 3, 10)
        cand_targets = torch.randint(0, 256, (2, 4, 3, 4))
        cand_valid = torch.tensor(
            [
                [
                    [True, True, False],
                    [False, False, False],
                    [True, False, False],
                    [True, True, True],
                ],
                [
                    [False, False, False],
                    [True, False, False],
                    [True, True, False],
                    [False, False, False],
                ],
            ]
        )

        h_out, ptr_logits = head(h, cand_feats, cand_targets, cand_valid)
        self.assertEqual(h_out.shape, (2, 4, 8))
        self.assertEqual(ptr_logits.shape, (2, 4, 256))
        self.assertTrue(torch.all(torch.isfinite(h_out)))
        self.assertTrue(torch.all(torch.isfinite(ptr_logits)))
        # All-masked candidate rows produce zero pointer logit delta.
        self.assertTrue(torch.equal(ptr_logits[0, 1], torch.zeros(256)))

        # Single-step sequence (B, 1, K, ...) matches full sequence slice at t=3.
        h_s, ptr_s = head(
            h[:, 3:4],
            cand_feats[:, 3:4],
            cand_targets[:, 3:4],
            cand_valid[:, 3:4],
        )
        self.assertEqual(h_s.shape, (2, 1, 8))
        self.assertEqual(ptr_s.shape, (2, 1, 256))
        torch.testing.assert_close(h_s, h_out[:, 3:4], atol=1e-5, rtol=1e-5)
        torch.testing.assert_close(ptr_s, ptr_logits[:, 3:4], atol=1e-5, rtol=1e-5)

        # Pointer-copy-only head with head-count divisor loop + chunked scatter + k_cap=0.
        ptr_only = motif_v3_head.MotifV3CandidateHead(
            hidden_dim=8,
            cand_dim=10,
            v3_dim=9,
            n_heads=4,
            dropout=0.0,
            use_attention=False,
            use_pointer_copy=True,
        )
        self.assertEqual(ptr_only.n_heads, 3)
        h_po, p_po = ptr_only(h, cand_feats, cand_targets, cand_valid)
        self.assertTrue(torch.equal(h_po, h))
        self.assertEqual(p_po.shape, (2, 4, 256))
        h_k0, p_k0 = ptr_only(
            h,
            torch.zeros(2, 4, 0, 10),
            torch.zeros(2, 4, 0, 4, dtype=torch.long),
            torch.zeros(2, 4, 0, dtype=torch.bool),
        )
        self.assertTrue(torch.equal(h_k0, h))
        self.assertEqual(p_k0.shape, (2, 4, 256))

        # Trigger chunked scatter path (n_rows > chunk_rows) and backward gather.
        probs = torch.rand(6, 2, requires_grad=True)
        tgts = torch.randint(0, 256, (6, 2))
        scattered = motif_v3_head._ChunkedBmmScatterAdd.apply(tgts, probs, 256, 4)
        self.assertEqual(scattered.shape, (6, 256))
        scattered.sum().backward()
        assert probs.grad is not None
        self.assertEqual(probs.grad.shape, (6, 2))

        probs_bf = probs.detach().clone().requires_grad_(True)
        scattered_bf = motif_v3_head._ChunkedBmmScatterAdd.apply(
            tgts, probs_bf, 256, 8, torch.bfloat16
        )
        self.assertEqual(scattered_bf.dtype, torch.float32)
        torch.testing.assert_close(scattered_bf, scattered, atol=2e-2, rtol=2e-2)
        g_out = torch.randn_like(scattered)
        probs_ref = probs.detach().clone().requires_grad_(True)
        motif_v3_head._ChunkedBmmScatterAdd.apply(tgts, probs_ref, 256, 4).backward(
            g_out
        )
        scattered_bf.backward(g_out)
        assert probs_ref.grad is not None and probs_bf.grad is not None
        self.assertEqual(probs_bf.grad.dtype, torch.float32)
        # Backward gathers fp32 grad_out directly so gradients match fp32 exactly.
        torch.testing.assert_close(probs_bf.grad, probs_ref.grad, atol=1e-6, rtol=1e-6)

        # Empty n_rows == 0 and multi-chunk n_rows > 8192 edge cases.
        empty_out = motif_v3_head._ChunkedBmmScatterAdd.apply(
            torch.zeros(0, 2, dtype=torch.long),
            torch.zeros(0, 2, dtype=torch.float32),
            256,
            8192,
            torch.bfloat16,
        )
        self.assertEqual(empty_out.shape, (0, 256))
        self.assertEqual(empty_out.dtype, torch.float32)
        big_probs = torch.rand(8200, 1)
        big_tgts = torch.randint(0, 256, (8200, 1))
        big_out = motif_v3_head._ChunkedBmmScatterAdd.apply(
            big_tgts, big_probs, 256, 8192, torch.bfloat16
        )
        self.assertEqual(big_out.shape, (8200, 256))
        gathered_big = big_out.gather(1, big_tgts).squeeze(-1)
        torch.testing.assert_close(
            gathered_big, big_probs.squeeze(-1), atol=2e-2, rtol=2e-2
        )
        torch.testing.assert_close(
            big_out.sum(dim=-1), big_probs.squeeze(-1), atol=2e-2, rtol=2e-2
        )

        # Forward + backward gradient parity of elementwise attention vs torch.matmul.
        assert (
            head.q_proj is not None
            and head.k_proj is not None
            and head.v_proj is not None
            and head.cand_bias is not None
            and head.out_proj is not None
            and head.attn_drop is not None
            and head.attn_out_norm is not None
            and head.attn_gate is not None
        )
        h_g = h.detach().clone().requires_grad_(True)
        cf_g = cand_feats.detach().clone().requires_grad_(True)
        h_out_g, _ = head(h_g, cf_g, cand_targets, cand_valid)
        w_out = torch.randn_like(h_out_g)
        (h_out_g * w_out).sum().backward()
        h_ref = h.detach().clone().requires_grad_(True)
        cf_ref = cand_feats.detach().clone().requires_grad_(True)
        h_norm_r = head.h_norm(h_ref)
        c_emb_r = head.cand_mlp(cf_ref.to(h_ref.dtype))
        q_r = head.q_proj(h_norm_r).view(2, 4, 2, 4).permute(0, 2, 1, 3)
        k_r = head.k_proj(c_emb_r).view(2, 4, 3, 2, 4).permute(0, 3, 1, 2, 4)
        v_r = head.v_proj(c_emb_r).view(2, 4, 3, 2, 4).permute(0, 3, 1, 2, 4)
        sc_r = torch.matmul(q_r.unsqueeze(-2), k_r.transpose(-1, -2)).squeeze(-2) * (
            1.0 / (head.head_dim**0.5)
        )
        sc_r = sc_r + head.cand_bias(c_emb_r).permute(0, 3, 1, 2)
        any_v = cand_valid.any(dim=-1, keepdim=True)
        safe_v = cand_valid.clone()
        safe_v[:, :, 0] = safe_v[:, :, 0] | (~any_v.squeeze(-1))
        sc_r = sc_r.masked_fill(~safe_v.unsqueeze(1), -1e4)
        attn_r = torch.softmax(sc_r.float(), dim=-1).to(h_ref.dtype)
        attn_r = attn_r * cand_valid.unsqueeze(1).to(h_ref.dtype)
        ctx_r = (
            torch.matmul(attn_r.unsqueeze(-2), v_r)
            .squeeze(-2)
            .permute(0, 2, 1, 3)
            .reshape(2, 4, 8)
        )
        attn_out_r = head.attn_out_norm(head.attn_drop(head.out_proj(ctx_r)))
        gate_r = torch.sigmoid(head.attn_gate(h_norm_r)) * any_v.to(h_ref.dtype)
        h_ref_out = h_ref + gate_r * attn_out_r
        torch.testing.assert_close(h_out_g, h_ref_out, atol=1e-5, rtol=1e-5)
        (h_ref_out * w_out).sum().backward()
        assert h_g.grad is not None and h_ref.grad is not None
        assert cf_g.grad is not None and cf_ref.grad is not None
        torch.testing.assert_close(h_g.grad, h_ref.grad, atol=1e-5, rtol=1e-5)
        torch.testing.assert_close(cf_g.grad, cf_ref.grad, atol=1e-5, rtol=1e-5)

        from unittest import mock

        with mock.patch.object(
            motif_v3_head.runtime, "is_tpu_device", return_value=True, autospec=True
        ):
            _, p_tpu = ptr_only(h, cand_feats, cand_targets, cand_valid)
            self.assertEqual(p_tpu.shape, (2, 4, 256))
            torch.testing.assert_close(p_tpu, p_po, atol=1e-5, rtol=1e-5)

            # Non-identity K4 fold table + all-masked row under bf16 TPU MXU bmm.
            idx256 = torch.arange(256, dtype=torch.long)
            k4_tbl = torch.stack(
                [idx256, (idx256 * 3 + 17) % 256, 255 - idx256, idx256 ^ 85], dim=0
            )
            h4_bf = torch.randn(4, 2, 8, dtype=torch.bfloat16)
            cf4_bf = torch.randn(4, 2, 3, 10, dtype=torch.bfloat16)
            ct4 = torch.randint(0, 256, (4, 2, 3, 4))
            cv4 = torch.tensor(
                [
                    [[True, True, False], [False, False, False]],
                    [[True, False, True], [False, False, False]],
                    [[False, True, True], [False, False, False]],
                    [[True, True, True], [False, False, False]],
                ]
            )
            ptr_bf = motif_v3_head.MotifV3CandidateHead(
                hidden_dim=8,
                cand_dim=10,
                v3_dim=8,
                n_heads=2,
                dropout=0.0,
                use_attention=True,
                use_pointer_copy=True,
            )
            assert ptr_bf.copy_scale is not None and ptr_bf.copy_gate_proj is not None
            with torch.no_grad():
                ptr_bf.copy_scale.fill_(3.0)
                ptr_bf.copy_gate_proj.bias.fill_(2.0)
            ptr_bf = ptr_bf.to(dtype=torch.bfloat16)
            h_bf_out, p_bf_out = ptr_bf(h4_bf, cf4_bf, ct4, cv4, k4_fold_table=k4_tbl)
            self.assertEqual(h_bf_out.shape, (4, 2, 8))
            self.assertEqual(p_bf_out.shape, (1, 2, 256))
            self.assertEqual(p_bf_out.dtype, torch.float32)
            self.assertTrue(torch.all(torch.isfinite(p_bf_out)))
            self.assertTrue(torch.equal(p_bf_out[0, 1], torch.zeros(256)))

            # Float32 folded TPU scatter path (tpu_chunk=2048).
            ptr_fp32 = motif_v3_head.MotifV3CandidateHead(
                hidden_dim=8,
                cand_dim=10,
                v3_dim=8,
                n_heads=2,
                dropout=0.0,
                use_attention=True,
                use_pointer_copy=True,
            )
            ptr_fp32.load_state_dict(ptr_bf.float().state_dict())
            _, p_tpu_fp32 = ptr_fp32(
                h4_bf.float(), cf4_bf.float(), ct4, cv4, k4_fold_table=k4_tbl
            )
            ptr_bf = ptr_bf.to(dtype=torch.bfloat16)

        _, p_cpu_fp32 = ptr_fp32(
            h4_bf.float(), cf4_bf.float(), ct4, cv4, k4_fold_table=k4_tbl
        )
        torch.testing.assert_close(p_tpu_fp32, p_cpu_fp32, atol=1e-5, rtol=1e-5)

        # Independent 4-stream reference scatter + tight tolerance vs TPU bf16 fold.
        _, p_unfolded = ptr_bf(h4_bf, cf4_bf, ct4, cv4, k4_fold_table=None)
        ref_folded = torch.zeros(1, 2, 256, dtype=torch.float32)
        for v_i in range(4):
            # View v_i emits logits over class c -> canonical class k4_tbl[v_i, c].
            ref_folded[0].scatter_add_(
                -1,
                k4_tbl[v_i].unsqueeze(0).expand(2, 256),
                p_unfolded[v_i] * 0.25,
            )
        self.assertGreater(float(ref_folded.abs().max()), 0.20)
        torch.testing.assert_close(p_bf_out, ref_folded, atol=5e-3, rtol=2e-2)
        _, p_cpu_k4 = ptr_bf(h4_bf, cf4_bf, ct4, cv4, k4_fold_table=k4_tbl)
        torch.testing.assert_close(p_bf_out, p_cpu_k4, atol=5e-3, rtol=2e-2)
        attn_only = motif_v3_head.MotifV3CandidateHead(
            hidden_dim=8,
            cand_dim=10,
            v3_dim=8,
            n_heads=2,
            dropout=0.0,
            use_attention=True,
            use_pointer_copy=False,
        )
        h_ao, p_ao = attn_only(h, cand_feats, cand_targets, cand_valid)
        self.assertEqual(h_ao.shape, (2, 4, 8))
        self.assertTrue(torch.equal(p_ao, torch.zeros(2, 4, 256)))


if __name__ == "__main__":
    unittest.main()
