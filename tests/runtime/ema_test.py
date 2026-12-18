from __future__ import annotations

import pytest
import torch
from torch import nn

from stepcovnet.runtime import ema


def test_public_all_exports_only() -> None:
    """``ema.__all__`` contains only public symbols."""
    assert ema.__all__
    assert all(not s.startswith("_") for s in ema.__all__)
    for sym in ema.__all__:
        assert hasattr(ema, sym), sym


def test_model_ema_update_swap_and_serialization() -> None:
    """Verify ``ModelEMA`` decay, shadow swap context, and state_dict roundtrip."""
    with pytest.raises(ValueError, match="momentum"):
        ema.ModelEMA(nn.Linear(2, 2), momentum=1.0)

    net = nn.Linear(3, 2, bias=False)
    with torch.no_grad():
        net.weight.fill_(1.0)
    tracker = ema.ModelEMA(net, momentum=0.5)
    with torch.no_grad():
        net.weight.fill_(3.0)
    tracker.update(net)

    with tracker.average_parameters(net):
        assert torch.allclose(net.weight, torch.full_like(net.weight, 2.0))
    assert torch.allclose(net.weight, torch.full_like(net.weight, 3.0))

    reloaded = ema.ModelEMA(nn.Linear(3, 2, bias=False), momentum=0.9)
    reloaded.load_state_dict(tracker.state_dict())
    assert reloaded.momentum == 0.5
    assert torch.allclose(reloaded.shadow["weight"], torch.full((2, 3), 2.0))


def test_model_ema_rejects_nested_apply_shadow() -> None:
    """Calling apply_shadow twice without restore must not clobber live weights."""
    net = nn.Linear(3, 2, bias=False)
    with torch.no_grad():
        net.weight.fill_(1.0)
    tracker = ema.ModelEMA(net, momentum=0.5)
    with torch.no_grad():
        net.weight.fill_(3.0)
    tracker.update(net)

    with tracker.average_parameters(net), pytest.raises(RuntimeError, match="restore"):
        tracker.apply_shadow(net)
    assert torch.allclose(net.weight, torch.full_like(net.weight, 3.0))
