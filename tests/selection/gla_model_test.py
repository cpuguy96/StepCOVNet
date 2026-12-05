"""Unit tests for vectorized parallel inter-chunk GLA parity and stability."""

from __future__ import annotations

import copy
import unittest

import torch
from torch.nn import functional as nn_func

from stepcovnet.selection import gla_model, models


class ParallelGlaParityTest(unittest.TestCase):
    """Verify parallel 1-matmul inter-chunk GLA matches recurrent GLA."""

    def test_parallel_vs_recurrent_fp32_parity_across_lengths_and_chunks(self) -> None:
        torch.manual_seed(17)
        for chunk_size in (16, 32):
            gla = gla_model.ChunkedGatedLinearAttention(
                d_model=64,
                n_heads=4,
                chunk_size=chunk_size,
                dropout=0.0,
            ).eval()
            for seq_len in (1, 15, 16, 64, 256, 512, 1024):
                with self.subTest(chunk_size=chunk_size, seq_len=seq_len):
                    batch = 1 if seq_len >= 512 else 2
                    x = torch.randn(batch, seq_len, 64, dtype=torch.float32)
                    valid_mask = torch.ones((batch, seq_len), dtype=torch.bool)
                    if seq_len > 3 and batch > 1:
                        valid_mask[1, seq_len - 2 :] = False
                    elif seq_len > 10:
                        valid_mask[0, seq_len - 3 :] = False
                    with torch.no_grad():
                        y_par = gla(x, valid_mask=valid_mask)
                        y_rec = gla.forward_recurrent(x, valid_mask=valid_mask)
                        err = float((y_par - y_rec).abs().max().item())
                        self.assertLess(err, 1e-4)

                        y_par_unmasked = gla(x)
                        y_rec_unmasked = gla.forward_recurrent(x)
                        err_unmasked = float(
                            (y_par_unmasked - y_rec_unmasked).abs().max().item()
                        )
                        self.assertLess(err_unmasked, 1e-4)

    def test_parallel_vs_recurrent_backward_and_extreme_decay_stability(self) -> None:
        torch.manual_seed(29)
        for chunk_size in (16, 32):
            gla_par = gla_model.ChunkedGatedLinearAttention(
                d_model=32,
                n_heads=2,
                chunk_size=chunk_size,
                dropout=0.0,
            )
            gla_rec = copy.deepcopy(gla_par)
            x_par = torch.randn(2, 70, 32, dtype=torch.float32, requires_grad=True)
            x_rec = x_par.detach().clone().requires_grad_(True)
            mask = torch.ones((2, 70), dtype=torch.bool)
            mask[1, 61:] = False

            y_par = gla_par(x_par, valid_mask=mask)
            y_rec = gla_rec.forward_recurrent(x_rec, valid_mask=mask)
            self.assertLess(float((y_par - y_rec).abs().max().item()), 1e-4)

            y_par.square().mean().backward()
            y_rec.square().mean().backward()
            assert x_par.grad is not None and x_rec.grad is not None
            self.assertLess(float((x_par.grad - x_rec.grad).abs().max().item()), 1e-4)
            for (name, p_par), (_, p_rec) in zip(
                gla_par.named_parameters(), gla_rec.named_parameters(), strict=True
            ):
                assert p_par.grad is not None and p_rec.grad is not None
                self.assertLess(
                    float((p_par.grad - p_rec.grad).abs().max().item()),
                    1e-4,
                    msg=f"Gradient mismatch on {name}",
                )

        # Verify large negative decay across 64 chunks (L=1024) never overflows upper-triangle exp().
        gla_neg = gla_model.ChunkedGatedLinearAttention(
            d_model=32,
            n_heads=2,
            chunk_size=16,
            dropout=0.0,
        )
        with torch.no_grad():
            gla_neg.g_proj.bias.fill_(-8.0)
        x_long = torch.randn(1, 1024, 32, dtype=torch.float32, requires_grad=True)
        with torch.amp.autocast("cpu", dtype=torch.bfloat16):
            y_long = gla_neg(x_long)
        self.assertTrue(torch.isfinite(y_long).all())
        y_long.square().mean().backward()
        assert x_long.grad is not None
        self.assertTrue(torch.isfinite(x_long.grad).all())
        self.assertTrue(
            all(
                torch.isfinite(p.grad).all()
                for p in gla_neg.parameters()
                if p.grad is not None
            )
        )

    def test_bidirectional_chunked_gla_forward_parity_and_backward(self) -> None:
        torch.manual_seed(41)
        for chunk_size in (16, 32):
            gla_fwd = gla_model.ChunkedGatedLinearAttention(
                d_model=32, n_heads=2, chunk_size=chunk_size, dropout=0.0
            ).eval()
            gla_bwd = gla_model.ChunkedGatedLinearAttention(
                d_model=32, n_heads=2, chunk_size=chunk_size, dropout=0.0
            ).eval()
            for seq_len in (0, 1, 15, 70):
                with self.subTest(chunk_size=chunk_size, seq_len=seq_len):
                    x = torch.randn(2, seq_len, 32, dtype=torch.float32)
                    mask = torch.ones((2, seq_len), dtype=torch.bool)
                    if seq_len > 3:
                        mask[1, seq_len - 2 :] = False
                    with torch.no_grad():
                        f_pack, b_pack = gla_model.bidirectional_chunked_gla_forward(
                            gla_fwd, gla_bwd, x, valid_mask=mask
                        )
                        f_ref = gla_fwd(x, valid_mask=mask)
                        b_ref = torch.flip(
                            gla_bwd(
                                torch.flip(x, dims=[1]),
                                valid_mask=torch.flip(mask, dims=[1]),
                            ),
                            dims=[1],
                        )
                    self.assertLess(
                        float((f_pack - f_ref).abs().max().item()) if seq_len else 0.0,
                        1e-5,
                    )
                    self.assertLess(
                        float((b_pack - b_ref).abs().max().item()) if seq_len else 0.0,
                        1e-5,
                    )

        # Backward gradient parity vs separate forward+reverse scans.
        gla_fwd_p = gla_model.ChunkedGatedLinearAttention(
            d_model=32, n_heads=2, chunk_size=16, dropout=0.0
        )
        gla_bwd_p = gla_model.ChunkedGatedLinearAttention(
            d_model=32, n_heads=2, chunk_size=16, dropout=0.0
        )
        gla_fwd_r = copy.deepcopy(gla_fwd_p)
        gla_bwd_r = copy.deepcopy(gla_bwd_p)
        x_p = torch.randn(2, 48, 32, dtype=torch.float32, requires_grad=True)
        x_r = x_p.detach().clone().requires_grad_(True)
        m = torch.ones((2, 48), dtype=torch.bool)
        m[0, 40:] = False

        fp, bp = gla_model.bidirectional_chunked_gla_forward(
            gla_fwd_p, gla_bwd_p, x_p, valid_mask=m
        )
        (0.5 * (fp + bp)).square().mean().backward()

        fr = gla_fwd_r(x_r, valid_mask=m)
        br = torch.flip(
            gla_bwd_r(torch.flip(x_r, dims=[1]), valid_mask=torch.flip(m, dims=[1])),
            dims=[1],
        )
        (0.5 * (fr + br)).square().mean().backward()

        assert x_p.grad is not None and x_r.grad is not None
        self.assertLess(float((x_p.grad - x_r.grad).abs().max().item()), 1e-5)
        for (_, pp), (_, pr) in zip(
            list(gla_fwd_p.named_parameters()) + list(gla_bwd_p.named_parameters()),
            list(gla_fwd_r.named_parameters()) + list(gla_bwd_r.named_parameters()),
            strict=True,
        ):
            assert pp.grad is not None and pr.grad is not None
            self.assertLess(float((pp.grad - pr.grad).abs().max().item()), 1e-5)

    def test_fused_qkv_and_shared_inter_tril_parity(self) -> None:
        torch.manual_seed(53)
        gla = gla_model.ChunkedGatedLinearAttention(
            d_model=48, n_heads=4, chunk_size=16, dropout=0.0
        ).eval()
        seq_len = 70
        x = torch.randn(2, seq_len, 48, dtype=torch.float32)
        n_chunks = (seq_len + 16 - 1) // 16
        inter_tril = torch.tril(
            torch.ones((n_chunks, n_chunks), dtype=torch.bool), diagonal=-1
        )
        with torch.no_grad():
            y_inter = gla(x, inter_tril=inter_tril)
            y_rec = gla.forward_recurrent(x)
        self.assertLess(float((y_inter - y_rec).abs().max().item()), 1e-5)

    def test_local_causal_attention_chunked_vs_dense_parity_and_grads(self) -> None:
        torch.manual_seed(71)
        w = 16
        for seq_len, use_mask in ((96, False), (85, False), (85, True)):
            with self.subTest(seq_len=seq_len, use_mask=use_mask):
                attn = gla_model._LocalCausalAttention(
                    64, 4, window_size=w, dropout=0.0
                ).eval()
                x_chunk = torch.randn(
                    2, seq_len, 64, dtype=torch.float32, requires_grad=True
                )
                x_ref = x_chunk.detach().clone().requires_grad_(True)
                valid_mask = None
                if use_mask:
                    valid_mask = torch.ones((2, seq_len), dtype=torch.bool)
                    valid_mask[1, seq_len - 19 :] = False

                y_chunk = attn(x_chunk, valid_mask=valid_mask)
                # Explicit dense sliding-window reference matching O(L^2) attention.
                b = int(x_ref.shape[0])
                q, k, v = (
                    attn.qkv(x_ref)
                    .view(b, seq_len, 3, attn.n_heads, attn.head_dim)
                    .permute(2, 0, 3, 1, 4)
                )
                idx = torch.arange(seq_len)
                diff = idx[:, None] - idx[None, :]
                keep = (diff >= 0) & (diff < w)
                if valid_mask is not None:
                    vm = valid_mask
                    diag = torch.eye(seq_len, dtype=torch.bool).view(
                        1, 1, seq_len, seq_len
                    )
                    dense_mask = (
                        keep.view(1, 1, seq_len, seq_len) & vm.view(b, 1, 1, seq_len)
                    ) | (diag & (~vm.view(b, 1, seq_len, 1)))
                else:
                    dense_mask = keep
                out_ref = nn_func.scaled_dot_product_attention(
                    q, k, v, attn_mask=dense_mask, dropout_p=0.0
                )
                y_ref = attn.out_drop(
                    attn.out_proj(out_ref.transpose(1, 2).reshape(b, seq_len, 64))
                )

                self.assertTrue(torch.isfinite(y_chunk).all())
                self.assertLess(float((y_chunk - y_ref).abs().max().item()), 1e-5)

                attn_ref = copy.deepcopy(attn)
                y_chunk.square().mean().backward()
                # Re-run dense with cloned params for clean param-grad comparison.
                q_r, k_r, v_r = (
                    attn_ref.qkv(x_ref)
                    .view(b, seq_len, 3, attn_ref.n_heads, attn_ref.head_dim)
                    .permute(2, 0, 3, 1, 4)
                )
                y_ref2 = attn_ref.out_drop(
                    attn_ref.out_proj(
                        nn_func.scaled_dot_product_attention(
                            q_r, k_r, v_r, attn_mask=dense_mask, dropout_p=0.0
                        )
                        .transpose(1, 2)
                        .reshape(b, seq_len, 64)
                    )
                )
                y_ref2.square().mean().backward()

                assert x_chunk.grad is not None and x_ref.grad is not None
                self.assertTrue(torch.isfinite(x_chunk.grad).all())
                self.assertLess(
                    float((x_chunk.grad - x_ref.grad).abs().max().item()), 1e-5
                )
                for (name, p_c), (_, p_r) in zip(
                    attn.named_parameters(), attn_ref.named_parameters(), strict=True
                ):
                    assert p_c.grad is not None and p_r.grad is not None
                    self.assertTrue(torch.isfinite(p_c.grad).all(), name)
                    self.assertLess(
                        float((p_c.grad - p_r.grad).abs().max().item()),
                        1e-5,
                        msg=f"Local causal grad mismatch on {name}",
                    )

    @unittest.skipUnless(
        torch.cuda.is_available(), "CUDA required for head_dim pad test"
    )
    def test_cuda_sdpa_head_dim_20_pad_parity(self) -> None:
        torch.manual_seed(83)
        device = torch.device("cuda")
        q_f32 = torch.randn(2, 4, 32, 20, device=device, dtype=torch.float32)
        k_f32 = torch.randn(2, 4, 32, 20, device=device, dtype=torch.float32)
        v_f32 = torch.randn(2, 4, 32, 20, device=device, dtype=torch.float32)
        bias_f32 = torch.randn(1, 4, 32, 32, device=device, dtype=torch.float32) * 0.25
        with torch.no_grad():
            ref = nn_func.scaled_dot_product_attention(
                q_f32, k_f32, v_f32, attn_mask=bias_f32, dropout_p=0.0
            )
            dtypes = [torch.float16]
            if torch.cuda.is_bf16_supported():
                dtypes.append(torch.bfloat16)
            for dt, tol in ((d, 2e-3 if d == torch.float16 else 1e-2) for d in dtypes):
                out = models._tpu_or_sdpa_attention(
                    q_f32.to(dt),
                    k_f32.to(dt),
                    v_f32.to(dt),
                    attn_mask=bias_f32.to(dt),
                    dropout_p=0.0,
                    training=False,
                )
                self.assertEqual(tuple(out.shape), (2, 4, 32, 20))
                self.assertLess(float((out.float() - ref).abs().max().item()), tol)


if __name__ == "__main__":
    unittest.main()
