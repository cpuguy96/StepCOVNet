from __future__ import annotations

import unittest

import torch

from stepcovnet.stage1.models.families import attention_blocks, common


class AttentionBlocksTest(unittest.TestCase):
    def test_public_only_all_exports(self) -> None:
        self.assertTrue(all(not s.startswith("_") for s in attention_blocks.__all__))
        for sym in attention_blocks.__all__:
            self.assertTrue(hasattr(attention_blocks, sym), sym)

    def test_masked_and_adaln_attention_blocks(self) -> None:
        x = torch.randn(1, 4, 16)
        valid = torch.ones(1, 4, dtype=torch.bool)
        attn_mask = common.build_sdpa_mask(valid)
        cond = torch.randn(1, 8)

        mhsa = attention_blocks.MaskedMultiHeadSelfAttention(
            16, 2, 0.0, use_rope=True, rope_base=10000.0
        )
        self.assertEqual(tuple(mhsa(x, attn_mask=attn_mask).shape), (1, 4, 16))

        adaln = attention_blocks.AdaLNZeroTransformerBlock(16, 2, 8, 0.0, 0.0)
        self.assertEqual(
            tuple(adaln(x, cond, valid_mask=valid, attn_mask=attn_mask).shape),
            (1, 4, 16),
        )

        hier = attention_blocks.MaskedHierarchicalAttnBlock(
            16, 2, 0.0, frames_per_beat=4, beats_per_chunk=2, max_chunks=4, cond_dim=8
        )
        h_beat = torch.randn(2, 4, 16)
        out = hier(
            h_beat,
            batch_size=1,
            n_beats=2,
            beat_mask=torch.ones(1, 2),
            cond=cond,
        )
        self.assertEqual(tuple(out.shape), (2, 4, 16))

        with self.assertRaises(ValueError):
            attention_blocks.MaskedMultiHeadSelfAttention(6, 2, 0.0, use_rope=True)


if __name__ == "__main__":
    unittest.main()
