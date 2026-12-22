from __future__ import annotations

import unittest

import torch

from stepcovnet.stage2 import constants
from stepcovnet.stage2.models.families import gla as gla_model
from stepcovnet.stage2.models.families.gla import layers


class SelectionGlaLayersTest(unittest.TestCase):
    def test_facade_reexports_all_gla_symbols(self) -> None:
        self.assertTrue(all(not sym.startswith("_") for sym in gla_model.__all__))
        for sym in gla_model.__all__:
            self.assertTrue(hasattr(gla_model, sym), sym)

    def test_k4_equivariant_linear_and_head_equivariance(self) -> None:
        torch.manual_seed(11)
        lin = layers.K4EquivariantLinear(4, 4, bias=True).eval()
        head = layers.K4EquivariantHead(4).eval()
        x = torch.randn(2, 5, 4, 4)
        perm = torch.tensor([0, 1, 2, 3], dtype=torch.long)

        y = lin(x)
        logits = head(y)
        self.assertEqual(y.shape, (2, 5, 4, 4))
        self.assertEqual(logits.shape, (2, 5, 256))

        # Check Klein-4 symmetry under LR flip (g=1), UD flip (g=2), HV (g=3).
        k4_perm_tbl = torch.from_numpy(constants.MIRROR_TABLES).to(torch.long)
        for g in (1, 2, 3):
            g_perm = perm ^ g
            y_perm = lin(x[..., g_perm, :])
            torch.testing.assert_close(y_perm, y[..., g_perm, :], atol=1e-5, rtol=1e-5)
            logits_perm = head(y_perm)
            expected = logits.index_select(-1, k4_perm_tbl[g])
            torch.testing.assert_close(logits_perm, expected, atol=1e-5, rtol=1e-5)

        flat_head = layers.K4EquivariantHead(4, in_dim=16)
        self.assertEqual(flat_head(torch.randn(2, 3, 16)).shape, (2, 3, 256))

    def test_chunked_gla_scan_step_parity_and_bidirectional_forward(self) -> None:
        torch.manual_seed(12)
        gla = layers.ChunkedGatedLinearAttention(
            d_model=16, n_heads=4, chunk_size=4, dropout=0.0
        ).eval()
        x = torch.randn(2, 9, 16)
        vm = torch.tensor(
            [
                [True, True, True, True, True, True, True, False, False],
                [True, True, True, True, True, True, False, False, False],
            ]
        )
        full = gla(x, valid_mask=vm)
        self.assertEqual(full.shape, (2, 9, 16))

        state = gla.init_static_state(2, device=x.device)
        step_outs = []
        for t in range(6):
            y_t, state = gla.forward_step(x[:, t : t + 1], state)
            step_outs.append(y_t)
        torch.testing.assert_close(
            torch.cat(step_outs, dim=1), full[:, :6], atol=1e-4, rtol=1e-4
        )

        # Direct _chunked_gla_scan + bidirectional_chunked_gla_forward smoke test.
        q = torch.randn(2, 2, 6, 4)
        k = torch.randn(2, 2, 6, 4)
        v = torch.randn(2, 2, 6, 4)
        log_g = -torch.rand(2, 2, 6, 4).clamp(min=0.05)
        tril_mask = torch.tril(torch.ones(3, 3, dtype=torch.bool), diagonal=0)
        inter_tril = torch.tril(torch.ones(2, 2, dtype=torch.bool), diagonal=-1)
        out_c = layers._chunked_gla_scan(
            q,
            k,
            v,
            log_g,
            seq_len=6,
            chunk_size=3,
            n_heads=2,
            head_dim=4,
            tril_mask=tril_mask,
            dev_type="cpu",
            is_fp16=False,
            compute_dtype=torch.float32,
            inter_tril=inter_tril,
        )
        self.assertEqual(out_c.shape, (2, 2, 6, 4))

        bwd = layers.ChunkedGatedLinearAttention(
            d_model=16, n_heads=4, chunk_size=4, dropout=0.0
        ).eval()
        yf, yb = layers.bidirectional_chunked_gla_forward(gla, bwd, x, valid_mask=vm)
        self.assertEqual(yf.shape, x.shape)
        self.assertEqual(yb.shape, x.shape)

    def test_eval_cache_grad_and_dtype_conversion(self) -> None:
        """Eval parameter cache skips grad-enabled passes and tracks weight dtype."""
        lin = layers.K4EquivariantLinear(4, 4).eval()
        head = layers.K4EquivariantHead(4).eval()
        x = torch.randn(2, 3, 4, 4)

        with torch.no_grad():
            _ = head(lin(x))
        self.assertIsNotNone(lin._eval_cache_val)
        self.assertIsNotNone(head._eval_head_val)

        # Eval mode with autograd enabled must not reuse cached detached tensors.
        for _ in range(2):
            lin.zero_grad(set_to_none=True)
            head.zero_grad(set_to_none=True)
            out = head(lin(x))
            out.sum().backward()
            self.assertIsNotNone(lin.weight.grad)
            self.assertIsNotNone(head.orbit_weight.grad)

        # Weight dtype cast in eval() must invalidate/miss fp32 cache cleanly.
        lin.half()
        head.half()
        with torch.no_grad():
            y_half = head(lin(x.half()))
        self.assertEqual(y_half.dtype, torch.float32)
        self.assertTrue(torch.isfinite(y_half).all())

        # Eval weight-only INT8 cache hit, disable, and validation guards.
        lin_tr = layers.K4EquivariantLinear(4, 4).train()
        lin_tr.set_weight_int8(True, dtype=torch.float32)
        lin_f = layers.K4EquivariantLinear(4, 4).eval()
        head_f = layers.K4EquivariantHead(4).eval()
        with torch.no_grad():
            _ = lin_f(x)
            _ = lin_f(x)
            lin_f.set_weight_int8(True, dtype=torch.float32)
            _ = lin_f(x)
            _ = lin_f(x)
            _ = lin_f._resolve_int8_params(torch.float32)
            lin_f._eval_int8_val = None
            _ = lin_f(x)
            lin_f.set_weight_int8(False)
            _ = lin_f(x)
            _ = lin_f._resolve_linear_params(torch.float32)
            _ = head_f(x)
            _ = head_f(x)
            _ = head_f._resolve_head_params(torch.float32)
        # Grad-enabled _resolve_int8_params skips caching.
        _ = lin_f._resolve_int8_params(torch.float32)
        with self.assertRaises(ValueError):
            layers.K4EquivariantLinear(0, 4)
        with self.assertRaises(ValueError):
            layers.K4EquivariantHead(0)
        with self.assertRaises(ValueError):
            head_f(torch.randn(2, 3))
        with self.assertRaises(ValueError):
            layers.K4EquivariantPanelRollHead(0)
        roll_h = layers.K4EquivariantPanelRollHead(4)
        with self.assertRaises(ValueError):
            roll_h(torch.randn(2, 3))
        with self.assertRaises(ValueError):
            layers.ChunkedGatedLinearAttention(d_model=15, n_heads=4)
        gla_a = layers.ChunkedGatedLinearAttention(16, 4, chunk_size=4).eval()
        gla_b = layers.ChunkedGatedLinearAttention(16, 4, chunk_size=2).eval()
        yf_mm, yb_mm = layers.bidirectional_chunked_gla_forward(
            gla_a, gla_b, torch.randn(1, 4, 16)
        )
        self.assertEqual(yf_mm.shape, (1, 4, 16))
        self.assertEqual(yb_mm.shape, (1, 4, 16))


if __name__ == "__main__":
    unittest.main()
