"""Public-API tests for ``stepcovnet.runtime.device`` and ``stepcovnet.runtime``."""

from __future__ import annotations

import pytest
import torch

from stepcovnet import runtime
from stepcovnet.runtime import device as device_mod


def test_public_all_exports_only() -> None:
    """Facade and ``device`` submodule expose strictly public ``__all__`` exports."""
    for mod in (runtime, device_mod):
        assert mod.__all__
        assert all(not s.startswith("_") for s in mod.__all__)
        for sym in mod.__all__:
            assert hasattr(mod, sym), sym


def test_device_resolution_amp_dtype_and_autocast() -> None:
    """Verify CPU device resolution, AMP validation, seeding, and autocast."""
    cpu = device_mod.resolve_device("cpu")
    assert cpu.type == "cpu"
    assert not device_mod.is_tpu_device(cpu)
    assert not device_mod.is_xla_device(cpu)
    assert device_mod.resolve_amp_dtype("fp32", cpu) is None
    assert device_mod.resolve_amp_dtype("bf16", cpu) == torch.bfloat16
    with pytest.raises(ValueError, match="precision"):
        device_mod.resolve_amp_dtype("invalid", cpu)

    device_mod.set_seed(123)
    with device_mod.autocast_context(cpu, None):
        x = torch.ones((2, 2))
        assert float(x.sum().item()) == 4.0
