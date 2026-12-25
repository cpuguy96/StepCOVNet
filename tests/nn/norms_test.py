from __future__ import annotations

import torch

from stepcovnet.nn import norms


def test_rmsnorm_preserves_exact_zero_rows_and_normalizes_nonzero() -> None:
    layer = norms.RmsNorm(8)
    assert norms.ItgptRmsNorm is norms.RmsNorm
    x = torch.tensor(
        [[0.0] * 8, [3.0, -4.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]],
        dtype=torch.float32,
        requires_grad=True,
    )
    out = layer(x)
    assert out.shape == x.shape
    assert torch.equal(out[0], torch.zeros(8))
    expected_rms = torch.sqrt(torch.mean(x[1].detach() ** 2) + layer.epsilon)
    assert torch.allclose(out[1], x[1].detach() / expected_rms, atol=1e-5)

    out.sum().backward()
    assert x.grad is not None
    assert torch.equal(x.grad[0], torch.zeros(8))


def test_rmsnorm_preserves_dtype_under_bf16() -> None:
    layer = norms.RmsNorm(16)
    x = torch.randn(2, 4, 16, dtype=torch.bfloat16)
    x[0, 1] = 0.0
    out = layer(x)
    assert out.dtype == torch.bfloat16
    assert torch.equal(out[0, 1], torch.zeros(16, dtype=torch.bfloat16))
