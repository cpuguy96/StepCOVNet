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

    with mock.patch.object(
        runtime, "get_system_ram_gib", return_value=128.0, autospec=True
    ):
        assert compile_mod.configure_inductor_for_host() is None


def test_patch_inductor_dynamic_conv_backward_routing() -> None:
    """1D/3D and NVIDIA CUDA conv backward route directly to ATen fallback."""
    registered: list[object] = []
    fallback_calls: list[tuple[object, ...]] = []
    orig_calls: list[tuple[object, ...]] = []

    class _FakeTensor:
        def __init__(self, shape: tuple[int, ...], device: str) -> None:
            self._shape = shape
            self._device = device

        def get_size(self) -> tuple[int, ...]:
            return self._shape

    class _FakeIR:
        @staticmethod
        def get_device_type(t: _FakeTensor) -> str:
            return t._device

    class _FakeConvMod:
        ir = _FakeIR

        @staticmethod
        def convolution_backward_lowering(*args: object) -> str:
            orig_calls.append(args)
            return "orig"

        @staticmethod
        def aten_convolution_backward_fallback(*args: object) -> str:
            fallback_calls.append(args)
            return "fallback"

    class _FakeLowering:
        @staticmethod
        def register_lowering(_op: object, *, type_promotion_kind: object = None):
            def _dec(fn: object) -> object:
                registered.append(fn)
                return fn

            return _dec

    with (
        mock.patch.object(compile_mod, "_CONV_BWD_LOWERING_PATCHED", False),
        mock.patch.object(torch.version, "hip", None),
    ):
        assert (
            compile_mod._patch_inductor_dynamic_conv_backward(
                conv_mod=_FakeConvMod, lowering_mod=_FakeLowering
            )
            is True
        )
        assert len(registered) == 1
        # Idempotent second call does not re-register.
        assert (
            compile_mod._patch_inductor_dynamic_conv_backward(
                conv_mod=_FakeConvMod, lowering_mod=_FakeLowering
            )
            is True
        )
        assert len(registered) == 1

        patched = registered[0]
        assert callable(patched)
        # 1D conv on CPU -> direct ATen fallback (no stride guard_int_seq).
        w1d = _FakeTensor((16, 16, 5), "cpu")
        x1d = _FakeTensor((4, 16, 192), "cpu")
        assert (
            patched(
                x1d,
                x1d,
                w1d,
                None,
                (1,),
                (2,),
                (1,),
                False,
                (0,),
                1,
                (True, True, False),
            )
            == "fallback"
        )
        # 2D conv on NVIDIA CUDA -> direct ATen fallback.
        w2d = _FakeTensor((16, 16, 3, 3), "cuda")
        x2d = _FakeTensor((4, 16, 8, 8), "cuda")
        assert (
            patched(
                x2d,
                x2d,
                w2d,
                None,
                (1, 1),
                (1, 1),
                (1, 1),
                False,
                (0, 0),
                1,
                (True, True, False),
            )
            == "fallback"
        )
        # 2D conv on CPU -> original lowering preserved.
        x2d_cpu = _FakeTensor((4, 16, 8, 8), "cpu")
        assert (
            patched(
                x2d_cpu,
                x2d_cpu,
                w2d,
                None,
                (1, 1),
                (1, 1),
                (1, 1),
                False,
                (0, 0),
                1,
                (True, True, False),
            )
            == "orig"
        )
        assert len(fallback_calls) == 2
        assert len(orig_calls) == 1
