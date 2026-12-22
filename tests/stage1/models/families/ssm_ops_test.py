from __future__ import annotations

import unittest

import torch

from stepcovnet.stage1.models.families import ssm_ops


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

        # Cover seq_len==0, valid_mask=None, 3D a_log, 2D d_skip, num_chunks==1
        empty_u = torch.empty(1, 0, 8)
        self.assertEqual(
            ssm_ops.selective_ssm_recurrent_ref(
                empty_u,
                empty_u,
                a_log,
                torch.empty(1, 0, 4),
                torch.empty(1, 0, 4),
                d_skip,
            ).shape[1],
            0,
        )
        self.assertEqual(
            ssm_ops.chunked_diagonal_ssm_scan(
                empty_u,
                empty_u,
                a_log,
                torch.empty(1, 0, 4),
                torch.empty(1, 0, 4),
                d_skip,
            ).shape[1],
            0,
        )
        y_3d = ssm_ops.selective_ssm_recurrent_ref(
            u, delta, a_log.unsqueeze(0), b_in, c_out, d_skip.unsqueeze(0)
        )
        y_3d_c = ssm_ops.chunked_diagonal_ssm_scan(
            u, delta, a_log.unsqueeze(0), b_in, c_out, d_skip.unsqueeze(0), chunk_size=8
        )
        self.assertTrue(torch.allclose(y_3d, y_3d_c, atol=1e-4))
        empty_x = torch.empty(1, 0, 16)
        self.assertEqual(fwd(empty_x).shape[1], 0)
        ef, eb = ssm_ops.bidirectional_selective_ssm_forward(fwd, bwd, empty_x)
        self.assertEqual(ef.shape[1], 0)
        self.assertEqual(eb.shape[1], 0)
        # Non-empty valid_mask=None covers _prep/_finish_output mask-free branches
        self.assertEqual(tuple(fwd(torch.randn(1, 4, 16)).shape), (1, 4, 16))


if __name__ == "__main__":
    unittest.main()
