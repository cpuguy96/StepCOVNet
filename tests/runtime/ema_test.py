from __future__ import annotations

import types
from unittest import mock

import pytest
import torch
from torch import nn

from stepcovnet import runtime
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
    reloaded.load_state_dict(tracker.state_dict(), device=torch.device("cpu"))
    assert reloaded.momentum == 0.5
    assert torch.allclose(reloaded.shadow["weight"], torch.full((2, 3), 2.0))

    # Empty state dict leaves existing momentum/shadow intact.
    reloaded.load_state_dict({})
    assert reloaded.momentum == 0.5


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


def test_ema_update_kernel_mixed_and_same_dtype() -> None:
    sh_a = torch.tensor([1.0, 2.0], dtype=torch.float32)
    sh_b = torch.tensor([4.0, 6.0], dtype=torch.float32)
    src_a = torch.tensor([3.0, 4.0], dtype=torch.bfloat16)
    src_b = torch.tensor([8.0, 10.0], dtype=torch.float32)
    ema.ema_update_kernel(0.5, sh_a, sh_b, src_a, src_b)
    torch.testing.assert_close(sh_a, torch.tensor([2.0, 3.0]))
    torch.testing.assert_close(sh_b, torch.tensor([6.0, 8.0]))


def test_model_ema_foreach_add_fallback_and_untracked_params() -> None:
    net = nn.Sequential(nn.Linear(2, 2), nn.Linear(2, 2))
    tracker = ema.ModelEMA(net, momentum=0.5)
    # Add a new parameter after initialization so apply_shadow/restore skip it.
    net.extra = nn.Parameter(torch.ones(2))  # type: ignore[attr-defined]
    ref = {k: v.clone() for k, v in tracker.shadow.items()}
    for name, param in net.named_parameters():
        if name in ref:
            ref[name].mul_(0.5).add_(param.detach().float(), alpha=0.5)

    def _boom_foreach_add(*_args: object, **_kwargs: object) -> None:
        raise RuntimeError("unsupported")

    prev_foreach_lerp = torch._foreach_lerp_
    prev_foreach_add = torch._foreach_add_
    try:
        torch._foreach_lerp_ = None  # type: ignore[assignment]
        torch._foreach_add_ = _boom_foreach_add  # type: ignore[assignment]
        tracker.update(net)
    finally:
        torch._foreach_lerp_ = prev_foreach_lerp
        torch._foreach_add_ = prev_foreach_add

    for name, expected in ref.items():
        torch.testing.assert_close(tracker.shadow[name], expected)
    # Add a parameter after update so apply_shadow/restore skip an untracked param.
    net.untracked = nn.Parameter(torch.ones(2))  # type: ignore[attr-defined]
    with tracker.average_parameters(net):
        pass


def test_model_ema_foreach_lerp_fast_path_and_fallback() -> None:
    """Verify fused _foreach_lerp_ is used when available and falls back cleanly."""
    torch.manual_seed(0)
    net = nn.Sequential(nn.Linear(4, 3), nn.Linear(3, 2))
    tracker = ema.ModelEMA(net, momentum=0.9)
    with torch.no_grad():
        for p in net.parameters():
            p.add_(torch.randn_like(p))
    ref = {k: v.clone() for k, v in tracker.shadow.items()}
    for name, param in net.named_parameters():
        ref[name].mul_(0.9).add_(param.detach().float(), alpha=0.1)

    orig_lerp = torch._foreach_lerp_
    lerp_calls: list[int] = []

    def _spy_lerp(
        shadows: list[torch.Tensor],
        srcs: list[torch.Tensor],
        weight: float,
    ) -> None:
        lerp_calls.append(len(shadows))
        orig_lerp(shadows, srcs, weight)

    def _forbid_mul(*_a: object, **_kw: object) -> None:
        raise AssertionError("_foreach_mul_ must not run when _foreach_lerp_ succeeds")

    prev_lerp = torch._foreach_lerp_
    prev_mul = torch._foreach_mul_
    try:
        torch._foreach_lerp_ = _spy_lerp  # type: ignore[assignment]
        torch._foreach_mul_ = _forbid_mul  # type: ignore[assignment]
        tracker.update(net)
    finally:
        torch._foreach_lerp_ = prev_lerp
        torch._foreach_mul_ = prev_mul
    assert lerp_calls == [len(ref)]
    for name, expected in ref.items():
        torch.testing.assert_close(tracker.shadow[name], expected, atol=1e-6, rtol=1e-6)

    # Mixed dtype params (bf16 model -> fp32 shadows) invoke _foreach_lerp_ and match reference.
    net_bf = nn.Sequential(nn.Linear(4, 3), nn.Linear(3, 2)).to(dtype=torch.bfloat16)
    tracker_bf = ema.ModelEMA(net_bf, momentum=0.8)
    with torch.no_grad():
        for p in net_bf.parameters():
            p.add_(torch.randn_like(p))
    ref_bf = {k: v.clone() for k, v in tracker_bf.shadow.items()}
    for name, param in net_bf.named_parameters():
        ref_bf[name].mul_(0.8).add_(param.detach().float(), alpha=0.2)
    lerp_calls.clear()
    try:
        torch._foreach_lerp_ = _spy_lerp  # type: ignore[assignment]
        torch._foreach_mul_ = _forbid_mul  # type: ignore[assignment]
        tracker_bf.update(net_bf)
    finally:
        torch._foreach_lerp_ = prev_lerp
        torch._foreach_mul_ = prev_mul
    assert lerp_calls == [len(ref_bf)]
    for name, expected in ref_bf.items():
        torch.testing.assert_close(
            tracker_bf.shadow[name], expected, atol=1e-6, rtol=1e-6
        )

    # RuntimeError in _foreach_lerp_ falls back cleanly to _foreach_mul_ + _foreach_add_.
    ref_fb = {k: v.clone() for k, v in tracker.shadow.items()}
    for name, param in net.named_parameters():
        ref_fb[name].mul_(0.9).add_(param.detach().float(), alpha=0.1)

    def _boom_lerp(*_a: object, **_kw: object) -> None:
        raise RuntimeError("lerp unsupported")

    try:
        torch._foreach_lerp_ = _boom_lerp  # type: ignore[assignment]
        tracker.update(net)
    finally:
        torch._foreach_lerp_ = prev_lerp
    for name, expected in ref_fb.items():
        torch.testing.assert_close(tracker.shadow[name], expected, atol=1e-6, rtol=1e-6)


def test_model_ema_cross_device_and_tpu_compiled_paths() -> None:
    fake_tpu = mock.create_autospec(torch.device, instance=True)
    fake_tpu.type = "tpu"

    class _FakeTpuTensor:
        def __init__(self, data: torch.Tensor, device: object) -> None:
            self._data = data
            self.device = device
            self.dtype = data.dtype
            self.requires_grad = True

        def detach(self) -> _FakeTpuTensor:
            return self

        def float(self) -> _FakeTpuTensor:
            return _FakeTpuTensor(self._data.float(), self.device)

        def clone(self) -> _FakeTpuTensor:
            return _FakeTpuTensor(self._data.clone(), self.device)

        def to(self, *, device: object = None, dtype: object = None) -> torch.Tensor:
            out = self._data if dtype is None else self._data.to(dtype=dtype)
            return out if device is None else out

        def mul_(self, alpha: float) -> _FakeTpuTensor:
            self._data.mul_(alpha)
            return self

        def add_(self, other: object, *, alpha: float = 1.0) -> _FakeTpuTensor:
            val = other._data if isinstance(other, _FakeTpuTensor) else other
            self._data.add_(val, alpha=alpha)  # type: ignore[arg-type]
            return self

        def lerp_(self, end: object, weight: float) -> _FakeTpuTensor:
            val = end._data if isinstance(end, _FakeTpuTensor) else end
            self._data.lerp_(val, weight)  # type: ignore[arg-type]
            return self

    # Cross-device scalar fallback (param on fake_tpu, shadow on CPU).
    net_cross = nn.Linear(2, 2, bias=False)
    tracker_cross = ema.ModelEMA(net_cross, momentum=0.5)
    tpu_p = _FakeTpuTensor(torch.full((2, 2), 3.0, dtype=torch.bfloat16), fake_tpu)
    fake_cross_model = types.SimpleNamespace(
        named_parameters=lambda: [("weight", tpu_p)]
    )
    tracker_cross.update(fake_cross_model)  # type: ignore[arg-type]
    torch.testing.assert_close(
        tracker_cross.shadow["weight"],
        0.5 * net_cross.weight.detach() + 1.5,
    )

    # TPU compiled path: compile hit/cache, fallback on error, and compile disabled.
    net_tpu = nn.Linear(2, 2, bias=True)
    p1 = _FakeTpuTensor(torch.ones(2, dtype=torch.float32), fake_tpu)
    p2 = _FakeTpuTensor(torch.full((2,), 3.0, dtype=torch.float32), fake_tpu)
    fake_tpu_model = types.SimpleNamespace(
        named_parameters=lambda: [("w", p1), ("b", p2)]
    )

    tracker_ok = ema.ModelEMA(net_tpu, momentum=0.5)
    tracker_ok.shadow = {"w": p1.clone(), "b": p2.clone()}
    calls: list[int] = []

    def _compiled_ok(momentum: float, *tensors: object) -> None:
        del momentum
        calls.append(len(tensors))

    with mock.patch.object(
        runtime, "compile_tpu_callable", return_value=_compiled_ok, autospec=True
    ):
        tracker_ok.update(fake_tpu_model)  # type: ignore[arg-type]
        tracker_ok.update(fake_tpu_model)  # type: ignore[arg-type]
    assert calls == [4, 4]

    prev_foreach_lerp = torch._foreach_lerp_
    prev_foreach_mul = torch._foreach_mul_
    try:
        torch._foreach_lerp_ = None  # type: ignore[assignment]
        torch._foreach_mul_ = None  # type: ignore[assignment]
        tracker_disabled = ema.ModelEMA(net_tpu, momentum=0.5)
        tracker_disabled.shadow = {"w": p1.clone(), "b": p2.clone()}
        with mock.patch.object(
            runtime,
            "compile_tpu_callable",
            return_value=ema.ema_update_kernel,
            autospec=True,
        ):
            tracker_disabled.update(fake_tpu_model)  # type: ignore[arg-type]

        tracker_err = ema.ModelEMA(net_tpu, momentum=0.5)
        tracker_err.shadow = {"w": p1.clone(), "b": p2.clone()}

        def _compiled_boom(*_args: object) -> None:
            raise RuntimeError("tpu ema boom")

        with mock.patch.object(
            runtime, "compile_tpu_callable", return_value=_compiled_boom, autospec=True
        ):
            tracker_err.update(fake_tpu_model)  # type: ignore[arg-type]
    finally:
        torch._foreach_lerp_ = prev_foreach_lerp
        torch._foreach_mul_ = prev_foreach_mul
