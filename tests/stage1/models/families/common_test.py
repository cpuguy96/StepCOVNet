from __future__ import annotations

import unittest
from unittest import mock

import torch
from torch.nn import functional as nn_func

from stepcovnet.stage1.models.families import common


class CommonTest(unittest.TestCase):
    def test_public_only_all_exports(self) -> None:
        self.assertTrue(all(not s.startswith("_") for s in common.__all__))
        for sym in common.__all__:
            self.assertTrue(hasattr(common, sym), sym)

    def test_helpers_and_blocks(self) -> None:
        x = torch.randn(1, 4, 8)
        lin = torch.nn.Linear(8, 8)
        common.init_linear_or_conv(lin)
        self.assertEqual(tuple(common.fp32_linear(x, lin).shape), (1, 4, 8))

        dw = torch.nn.Conv1d(8, 8, kernel_size=3, padding=1, groups=8)
        self.assertEqual(
            tuple(common.depthwise_conv1d(dw, x.transpose(1, 2)).shape), (1, 8, 4)
        )

        mask = torch.tensor([[True, False], [True, True]])
        self.assertEqual(tuple(common.expand_beat_mask(mask, 3).shape), (2, 6, 1))
        self.assertEqual(tuple(common.build_sdpa_mask(mask).shape), (2, 1, 2, 2))

        dp = common.DropPath(0.1)
        dp.train()
        self.assertEqual(tuple(dp(x).shape), (1, 4, 8))

        sc = common.ScalarCondEncoder(8, diff_min=1.0, diff_max=15.0)
        _bpm_cond, cond = sc(torch.tensor([[140.0]]), torch.tensor([[8.0]]))
        self.assertEqual(tuple(cond.shape), (1, 8))

        film = common.ZeroInitFiLM(8, 8)
        self.assertEqual(tuple(film(x, cond, torch.ones(1, 4)).shape), (1, 4, 8))
        self.assertEqual(tuple(film(x, cond, None).shape), (1, 4, 8))

        blk = common.MaskedDilatedConvBlock(8, kernel_size=3, dilation=1, dropout=0.0)
        self.assertEqual(tuple(blk(x, torch.ones(1, 4, 1)).shape), (1, 4, 8))

        head = common.MaskedConvHead(8, dropout=0.0)
        self.assertEqual(
            tuple(head(torch.randn(1, 2, 8), torch.ones(1, 2)).shape), (1, 2, 8)
        )

    def test_depthwise_conv1d_fp16_autocast_guard_with_fp32_input(self) -> None:
        dw = torch.nn.Conv1d(8, 8, kernel_size=3, padding=1, groups=8, bias=True)
        x = torch.randn(1, 8, 12, dtype=torch.float32)
        ref = dw(x)

        with (
            mock.patch.object(
                torch.Tensor,
                "is_cuda",
                new_callable=mock.PropertyMock,
                return_value=True,
            ),
            mock.patch.object(
                torch, "is_autocast_enabled", autospec=True, return_value=True
            ) as spy_enabled,
            mock.patch.object(
                torch, "get_autocast_dtype", autospec=True, return_value=torch.float16
            ) as spy_dtype,
            mock.patch.object(
                nn_func, "conv1d", wraps=nn_func.conv1d, autospec=True
            ) as spy_conv1d,
        ):
            out = common.depthwise_conv1d(dw, x)

        spy_enabled.assert_any_call("cuda")
        spy_dtype.assert_any_call("cuda")
        spy_conv1d.assert_called_once()
        self.assertEqual(out.dtype, torch.float32)
        self.assertLess(float((out - ref).abs().max().item()), 1e-6)

        if torch.cuda.is_available():
            dw_cuda = dw.cuda()
            x_cuda = x.cuda()
            with torch.amp.autocast("cuda", dtype=torch.float16):
                out_cuda = common.depthwise_conv1d(dw_cuda, x_cuda)
            self.assertEqual(out_cuda.dtype, torch.float32)
            self.assertTrue(torch.isfinite(out_cuda).all())
            self.assertLess(float((out_cuda.cpu() - ref).abs().max().item()), 1e-5)

    def test_pool_subbeat_conv1d_parity_and_grads(self) -> None:
        torch.manual_seed(17)
        for groups, bias in ((1, False), (1, True), (8, False), (8, True)):
            conv_ref = torch.nn.Conv1d(
                8, 8, kernel_size=6, stride=6, groups=groups, bias=bias
            )
            conv_fast = torch.nn.Conv1d(
                8, 8, kernel_size=6, stride=6, groups=groups, bias=bias
            )
            conv_fast.load_state_dict(conv_ref.state_dict())
            x_ref = torch.randn(2, 4, 6, 8, requires_grad=True)
            x_fast = x_ref.detach().clone().requires_grad_(True)
            m_2d = torch.tensor([[1.0, 1.0, 0.0, 0.0], [1.0, 1.0, 1.0, 0.0]]).view(
                2, 4, 1, 1
            )
            y_ref = conv_ref(
                (x_ref * m_2d).reshape(2, 24, 8).transpose(1, 2)
            ).transpose(1, 2)
            y_fast = common.pool_subbeat_conv1d(x_fast, conv_fast, m_sub=m_2d)
            self.assertLess(float((y_ref - y_fast).abs().max().item()), 1e-6)
            y_ref.square().mean().backward()
            y_fast.square().mean().backward()
            assert x_ref.grad is not None and x_fast.grad is not None
            self.assertLess(float((x_ref.grad - x_fast.grad).abs().max().item()), 1e-6)
            assert (
                conv_ref.weight.grad is not None and conv_fast.weight.grad is not None
            )
            self.assertLess(
                float(
                    (conv_ref.weight.grad - conv_fast.weight.grad).abs().max().item()
                ),
                1e-6,
            )

    def test_unpool_conv_transpose_and_fused_cat_linear_parity(self) -> None:
        torch.manual_seed(23)
        # Verify exact algebraic identity in fp64 (1e-12) and fp32 parity
        # across CPU BLAS GEMM blocking orders (1e-5).
        for dtype, tol in ((torch.float64, 1e-12), (torch.float32, 1e-5)):
            for bias in (False, True):
                ct = torch.nn.ConvTranspose1d(
                    12, 8, kernel_size=6, stride=6, bias=bias, dtype=dtype
                )
                x = torch.randn(2, 4, 12, dtype=dtype, requires_grad=True)
                m = torch.ones(2, 24, 1, dtype=dtype)
                m[1, 18:, :] = 0.0
                y_ref = ct(x.transpose(1, 2)).transpose(1, 2) * m
                y_fast = common.unpool_subbeat_conv_transpose1d(x, ct, m_sub=m)
                torch.testing.assert_close(y_fast, y_ref, atol=tol, rtol=tol)
                g = torch.randn_like(y_ref)
                params = (x, ct.weight, ct.bias) if bias else (x, ct.weight)
                for gf, gr in zip(
                    torch.autograd.grad(y_fast, params, g),
                    torch.autograd.grad(y_ref, params, g),
                    strict=True,
                ):
                    torch.testing.assert_close(gf, gr, atol=tol, rtol=tol)

                fc = torch.nn.Linear(16, 8, bias=bias, dtype=dtype)
                a = torch.randn(2, 24, 8, dtype=dtype, requires_grad=True)
                b = torch.randn(2, 24, 8, dtype=dtype, requires_grad=True)
                yc_ref = fc(torch.cat([a, b], dim=-1)) * m
                yc_fast = common.fused_cat_linear(a, b, fc, mask=m)
                torch.testing.assert_close(yc_fast, yc_ref, atol=tol, rtol=tol)
                gc = torch.randn_like(yc_ref)
                cparams = (a, b, fc.weight, fc.bias) if bias else (a, b, fc.weight)
                for gf, gr in zip(
                    torch.autograd.grad(yc_fast, cparams, gc),
                    torch.autograd.grad(yc_ref, cparams, gc),
                    strict=True,
                ):
                    torch.testing.assert_close(gf, gr, atol=tol, rtol=tol)

                # Cover unmasked (m_sub=None / mask=None) fast paths.
                y_unmasked = common.unpool_subbeat_conv_transpose1d(x, ct, m_sub=None)
                torch.testing.assert_close(
                    y_unmasked,
                    ct(x.transpose(1, 2)).transpose(1, 2),
                    atol=tol,
                    rtol=tol,
                )
                yc_unmasked = common.fused_cat_linear(a, b, fc, mask=None)
                torch.testing.assert_close(
                    yc_unmasked,
                    fc(torch.cat([a, b], dim=-1)),
                    atol=tol,
                    rtol=tol,
                )


if __name__ == "__main__":
    unittest.main()
