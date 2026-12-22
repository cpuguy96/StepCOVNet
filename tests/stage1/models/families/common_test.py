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


if __name__ == "__main__":
    unittest.main()
