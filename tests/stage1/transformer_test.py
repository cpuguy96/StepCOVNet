from __future__ import annotations

import unittest
from unittest import mock

import torch
from torch.nn import functional as nn_func

from stepcovnet import runtime
from stepcovnet.stage1.models.baselines import transformer


class TransformerTest(unittest.TestCase):
    def test_rms_norm_fast_path_and_compile_tpu_fallback_parity(self) -> None:
        torch.manual_seed(0)
        norm = transformer.ItgptRmsNorm(16, epsilon=1e-6)
        with torch.no_grad():
            norm.scale.copy_(torch.linspace(0.75, 1.25, 16))
        x_fp32 = torch.randn(2, 5, 16, dtype=torch.float32)
        x_bf16 = x_fp32.to(torch.bfloat16)

        with mock.patch.object(
            nn_func, "rms_norm", wraps=nn_func.rms_norm, autospec=True
        ) as spy_rms:
            y_eager = norm(x_fp32)
            y_bf16 = norm(x_bf16)
        self.assertEqual(spy_rms.call_count, 2)
        self.assertEqual(y_eager.dtype, torch.float32)
        self.assertEqual(y_bf16.dtype, torch.bfloat16)

        with (
            mock.patch.object(
                torch.compiler, "is_compiling", autospec=True, return_value=True
            ),
            mock.patch.object(
                nn_func,
                "rms_norm",
                wraps=nn_func.rms_norm,
                autospec=True,
            ) as spy_compiling,
        ):
            y_comp = norm(x_fp32)
            y_comp_bf16 = norm(x_bf16)
        spy_compiling.assert_not_called()
        self.assertLess(float((y_eager - y_comp).abs().max().item()), 1e-6)
        self.assertLess(
            float((y_bf16.float() - y_comp_bf16.float()).abs().max().item()), 1e-2
        )

        with (
            mock.patch.object(
                runtime, "is_tpu_device", autospec=True, return_value=True
            ),
            mock.patch.object(
                nn_func, "rms_norm", wraps=nn_func.rms_norm, autospec=True
            ) as spy_tpu,
        ):
            y_tpu = norm(x_fp32)
        spy_tpu.assert_not_called()
        self.assertLess(float((y_eager - y_tpu).abs().max().item()), 1e-6)

        if torch.cuda.is_available():
            norm_cuda = norm.cuda()
            x_cuda = x_fp32.cuda()
            with torch.amp.autocast("cuda", dtype=torch.float16):
                y_cuda_eager = norm_cuda(x_cuda.half())
            with mock.patch.object(
                torch.compiler, "is_compiling", autospec=True, return_value=True
            ):
                y_cuda_fallback = norm_cuda(x_cuda.half())
            self.assertEqual(y_cuda_eager.dtype, torch.float16)
            self.assertLess(
                float((y_cuda_eager - y_cuda_fallback).abs().max().item()), 1e-3
            )


if __name__ == "__main__":
    unittest.main()
