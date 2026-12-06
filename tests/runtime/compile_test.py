"""Public-API tests for ``stepcovnet.runtime.compile``."""

from __future__ import annotations

from unittest import mock

import torch
from torch import nn

from stepcovnet import runtime
from stepcovnet.runtime import compile as compile_mod


def test_public_all_exports_only() -> None:
    """``compile.__all__`` contains only public symbols."""
    assert compile_mod.__all__
    assert all(not s.startswith("_") for s in compile_mod.__all__)
    for sym in compile_mod.__all__:
        assert hasattr(compile_mod, sym), sym


def test_compile_for_device_lr_and_cpu_state() -> None:
    """Verify LR warmup/cosine curve, CPU state transfer, and host compile skip."""
    net = nn.Linear(4, 2)
    out_net = compile_mod.compile_for_device(net, torch.device("cpu"), enable=False)
    assert out_net is net

    assert (
        compile_mod.compute_warmup_cosine_lr(
            0, peak_lr=1e-3, min_lr=1e-4, warmup_steps=10, total_steps=100
        )
        == 1e-4
    )
    assert (
        compile_mod.compute_warmup_cosine_lr(
            10, peak_lr=1e-3, min_lr=1e-4, warmup_steps=10, total_steps=100
        )
        == 1e-3
    )

    assert not compile_mod.supports_fused_adam(list(net.parameters()))
    state = compile_mod.to_cpu_state({"w": net.weight, "meta": [1, "ok"]})
    assert not state["w"].requires_grad
    assert state["meta"] == [1, "ok"]

    with mock.patch.object(runtime, "get_system_ram_gib", return_value=128.0):
        assert compile_mod.configure_inductor_for_host() is None
