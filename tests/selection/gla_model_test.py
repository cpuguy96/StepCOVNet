"""Unit tests for vectorized parallel inter-chunk GLA parity and stability."""

from __future__ import annotations

import copy
import unittest

import torch

from stepcovnet.selection import gla_model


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


if __name__ == "__main__":
    unittest.main()
