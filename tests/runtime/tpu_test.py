"""Public-API tests for ``stepcovnet.runtime.tpu``."""

from __future__ import annotations

from unittest import mock

import torch
from torch import nn

from stepcovnet.runtime import tpu


def test_public_all_exports_only() -> None:
    """``tpu.__all__`` contains only public symbols."""
    assert tpu.__all__
    assert all(not s.startswith("_") for s in tpu.__all__)
    for sym in tpu.__all__:
        assert hasattr(tpu, sym), sym


def test_clip_grad_norm_cpu_and_prepare_model_for_tpu() -> None:
    """Exercise ``clip_grad_norm``, ``optimizer_step``, and LayerNorm wrapping."""
    net = nn.Sequential(nn.Linear(4, 4), nn.LayerNorm(4))
    x = torch.randn((2, 4))
    loss = net(x).sum()
    loss.backward()

    cpu = torch.device("cpu")
    norm = tpu.clip_grad_norm(net.parameters(), 1.0, cpu)
    assert float(norm) >= 0.0

    fake_tpu = mock.Mock(spec=torch.device)
    fake_tpu.type = "tpu"
    wrapped = tpu.prepare_model_for_tpu(net, fake_tpu)
    assert wrapped is net
    out = net[1](torch.randn((2, 4), dtype=torch.bfloat16))
    assert out.dtype == torch.bfloat16
