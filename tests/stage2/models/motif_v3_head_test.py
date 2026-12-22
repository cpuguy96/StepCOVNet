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

        from unittest import mock

        with mock.patch.object(
            motif_v3_head.runtime, "is_tpu_device", return_value=True, autospec=True
        ):
            _, p_tpu = ptr_only(h, cand_feats, cand_targets, cand_valid)
            self.assertEqual(p_tpu.shape, (2, 4, 256))
            torch.testing.assert_close(p_tpu, p_po, atol=1e-5, rtol=1e-5)


if __name__ == "__main__":
    unittest.main()
