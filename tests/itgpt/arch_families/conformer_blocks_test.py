"""Public-API tests for stepcovnet.itgpt.arch_families.conformer_blocks."""

from __future__ import annotations

import unittest

import torch

from stepcovnet.itgpt.arch_families import common, conformer_blocks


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


if __name__ == "__main__":
    unittest.main()
