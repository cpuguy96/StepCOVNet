"""Public-API tests for stepcovnet.itgpt.arch_families.ssm_ops."""

from __future__ import annotations

import unittest

import torch

from stepcovnet.itgpt.arch_families import ssm_ops


class SsmOpsTest(unittest.TestCase):
    def test_public_only_all_exports(self) -> None:
        self.assertTrue(all(not s.startswith("_") for s in ssm_ops.__all__))
        for sym in ssm_ops.__all__:
            self.assertTrue(hasattr(ssm_ops, sym), sym)

    def test_scan_parity_and_bidirectional_ssm(self) -> None:
        u = torch.randn(1, 6, 8)
        delta = torch.rand(1, 6, 8) * 0.2
        a_log = torch.zeros(8, 4)
        b_in = torch.randn(1, 6, 4)
        c_out = torch.randn(1, 6, 4)
        d_skip = torch.ones(8)
        mask = torch.ones(1, 6)

        y_ref = ssm_ops.selective_ssm_recurrent_ref(
            u, delta, a_log, b_in, c_out, d_skip, valid_mask=mask
        )
        y_chunk = ssm_ops.chunked_diagonal_ssm_scan(
            u, delta, a_log, b_in, c_out, d_skip, chunk_size=2, valid_mask=mask
        )
        self.assertTrue(torch.allclose(y_ref, y_chunk, atol=1e-4))

        fwd = ssm_ops.SelectiveSSM(16, d_state=4, expand=2, d_conv=3, chunk_size=2)
        bwd = ssm_ops.SelectiveSSM(16, d_state=4, expand=2, d_conv=3, chunk_size=2)
        x = torch.randn(1, 6, 16)
        out, _ = ssm_ops.bidirectional_selective_ssm_forward(
            fwd, bwd, x, valid_mask=mask
        )
        self.assertEqual(tuple(out.shape), (1, 6, 16))


if __name__ == "__main__":
    unittest.main()
