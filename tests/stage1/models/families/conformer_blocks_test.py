from __future__ import annotations

import unittest

import torch

from stepcovnet.stage1.models.baselines import transformer
from stepcovnet.stage1.models.families import common, conformer_blocks


class ConformerBlocksTest(unittest.TestCase):
    def test_public_only_all_exports(self) -> None:
        self.assertTrue(all(not s.startswith("_") for s in conformer_blocks.__all__))
        for sym in conformer_blocks.__all__:
            self.assertTrue(hasattr(conformer_blocks, sym), sym)

    def test_conformer_and_bi_blocks(self) -> None:
        x = torch.randn(1, 4, 16)
        valid = torch.ones(1, 4, dtype=torch.bool)
        attn_mask = common.build_sdpa_mask(valid)
        cond = torch.randn(1, 8)

        conv_mod = conformer_blocks.ConformerConvModule(16, kernel_size=3, dropout=0.0)
        self.assertEqual(tuple(conv_mod(x, valid.unsqueeze(-1)).shape), (1, 4, 16))

        blocks = conformer_blocks.build_bigla_conformer_blocks(
            16,
            2,
            8,
            n_layers=2,
            conformer_interval=2,
            gla_chunk_size=2,
            dropout_rate=0.0,
            drop_path_rate=0.0,
            force_conformer=False,
            use_deltanet=False,
        )
        self.assertEqual(len(blocks), 2)
        h = x
        for blk in blocks:
            h = blk(h, cond, valid_mask=valid, attn_mask=attn_mask)
        self.assertEqual(tuple(h.shape), (1, 4, 16))

    def test_six_conformer_blocks_zero_input_has_finite_gradients(self) -> None:
        """Exact-zero silence-negative inputs must keep zero output and finite grads."""
        torch.manual_seed(0)
        x = torch.zeros(2, 8, 32, requires_grad=True)
        valid = torch.ones(2, 8, dtype=torch.bool)
        attn_mask = common.build_sdpa_mask(valid)
        cond = torch.randn(2, 16)
        blocks = torch.nn.ModuleList(
            [
                conformer_blocks.AdaLNZeroConformerBlock(
                    32, 4, 16, conv_kernel_size=3, dropout=0.0, drop_path=0.0
                )
                for _ in range(6)
            ]
        )
        h = x
        for blk in blocks:
            h = blk(h, cond, valid_mask=valid, attn_mask=attn_mask)
        self.assertEqual(float(h.abs().max().item()), 0.0)
        (h.sum() + 0.0).backward()
        assert x.grad is not None
        self.assertTrue(bool(torch.isfinite(x.grad).all().item()))
        self.assertLess(float(x.grad.abs().max().item()), 1e3)
        for name, param in blocks.named_parameters():
            if param.grad is not None:
                self.assertTrue(
                    bool(torch.isfinite(param.grad).all().item()),
                    f"non-finite grad in {name}",
                )

    def test_rms_norm_propagates_nan_while_masking_exact_zeros(self) -> None:
        """NaN rows must propagate (never convert to 0.0) while exact-zero rows stay 0."""
        norm = transformer.ItgptRmsNorm(16)
        x = torch.randn(1, 3, 16)
        x[0, 0].zero_()
        x[0, 2, 5] = float("nan")
        out = norm(x)
        self.assertTrue(bool((out[0, 0] == 0.0).all().item()))
        self.assertTrue(bool(torch.isfinite(out[0, 1]).all().item()))
        self.assertTrue(bool(torch.isnan(out[0, 2]).any().item()))


if __name__ == "__main__":
    unittest.main()
