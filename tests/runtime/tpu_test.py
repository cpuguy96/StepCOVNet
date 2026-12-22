from __future__ import annotations

import collections
import sys
import types
from unittest import mock

import torch
from torch import nn

from stepcovnet import runtime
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
    assert tpu.prepare_model_for_tpu(net, cpu) is net

    fake_tpu = mock.create_autospec(torch.device, instance=True)
    fake_tpu.type = "tpu"
    wrapped = tpu.prepare_model_for_tpu(net, fake_tpu)
    assert wrapped is net
    out_bf16 = net[1](torch.randn((2, 4), dtype=torch.bfloat16))
    assert out_bf16.dtype == torch.bfloat16
    out_fp32 = net[1](torch.randn((2, 4), dtype=torch.float32))
    assert out_fp32.dtype == torch.float32


def test_mark_step_and_synchronize_all_devices(monkeypatch) -> None:
    cpu = torch.device("cpu")
    tpu.mark_step(cpu)
    tpu.synchronize(cpu)

    cuda_dev = torch.device("cuda", 0)
    with (
        mock.patch.object(torch.cuda, "is_available", return_value=True, autospec=True),
        mock.patch.object(torch.cuda, "synchronize", autospec=True) as mock_cuda_sync,
    ):
        tpu.synchronize(cuda_dev)
    mock_cuda_sync.assert_called_once_with(cuda_dev)

    fake_xla = mock.create_autospec(torch.device, instance=True)
    fake_xla.type = "xla"
    marked: list[bool] = []
    fake_xla_mod = types.ModuleType("torch_xla")
    fake_core_mod = types.ModuleType("torch_xla.core")
    fake_xm_mod = types.ModuleType("torch_xla.core.xla_model")
    fake_xm_mod.mark_step = lambda: marked.append(True)  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "torch_xla", fake_xla_mod)
    monkeypatch.setitem(sys.modules, "torch_xla.core", fake_core_mod)
    monkeypatch.setitem(sys.modules, "torch_xla.core.xla_model", fake_xm_mod)

    tpu.mark_step(fake_xla)
    assert marked == [True]
    tpu.synchronize(fake_xla)
    assert marked == [True, True]

    # Native TPU synchronize falls back to torch.tpu.synchronize when accelerator lacks it.
    fake_tpu = mock.create_autospec(torch.device, instance=True)
    fake_tpu.type = "tpu"
    tpu_syncs: list[bool] = []
    monkeypatch.setattr(torch, "accelerator", None, raising=False)
    monkeypatch.setattr(
        torch,
        "tpu",
        types.SimpleNamespace(synchronize=lambda: tpu_syncs.append(True)),
        raising=False,
    )
    tpu.synchronize(fake_tpu)
    assert tpu_syncs == [True]
    monkeypatch.setattr(torch, "tpu", types.SimpleNamespace(), raising=False)
    tpu.synchronize(fake_tpu)


def test_compile_tpu_callable_and_clip_grad_norm_tpu_paths() -> None:
    def _sample(x: torch.Tensor) -> torch.Tensor:
        return x

    cpu = torch.device("cpu")
    assert tpu.compile_tpu_callable(_sample, cpu) is _sample

    fake_tpu = mock.create_autospec(torch.device, instance=True)
    fake_tpu.type = "tpu"
    compiled_sentinel = lambda x: x  # noqa: E731
    with mock.patch.object(
        torch, "compile", return_value=compiled_sentinel, autospec=True
    ):
        assert tpu.compile_tpu_callable(_sample, fake_tpu) is compiled_sentinel
    with mock.patch.object(
        torch, "compile", side_effect=RuntimeError("no tpu"), autospec=True
    ):
        assert tpu.compile_tpu_callable(_sample, fake_tpu) is _sample

    # Direct kernel test on real CPU tensors.
    g1 = torch.tensor([3.0, 4.0])
    g2 = torch.tensor([0.0, 0.0])
    total = tpu.clip_grads_by_norm_kernel(2.5, g1, g2)
    torch.testing.assert_close(total, torch.tensor(5.0))
    torch.testing.assert_close(g1, torch.tensor([1.5, 2.0]), atol=1e-5, rtol=1e-5)

    # TPU clip_grad_norm paths using a lightweight TPU-typed grad proxy.
    class _FakeTpuGrad:
        def __init__(self, t: torch.Tensor) -> None:
            self.device = fake_tpu
            self._t = t

    net_empty = nn.Linear(2, 2)
    assert float(tpu.clip_grad_norm(net_empty.parameters(), 1.0, fake_tpu)) == 0.0

    tpu.TPU_CLIP_CACHE.clear()
    try:
        param_ok = types.SimpleNamespace(grad=_FakeTpuGrad(torch.ones(2)))
        with mock.patch.object(
            runtime,
            "compile_tpu_callable",
            return_value=lambda _m, *_gs: torch.tensor(1.5),
            autospec=True,
        ):
            assert float(tpu.clip_grad_norm([param_ok], 1.0, fake_tpu)) == 1.5
            # Cached hit.
            assert float(tpu.clip_grad_norm([param_ok], 1.0, fake_tpu)) == 1.5

        tpu.TPU_CLIP_CACHE.clear()
        real_p = nn.Parameter(torch.ones(2))
        real_p.grad = torch.tensor([3.0, 4.0])
        with (
            mock.patch.object(
                runtime,
                "compile_tpu_callable",
                return_value=tpu.clip_grads_by_norm_kernel,
                autospec=True,
            ),
            mock.patch.object(
                torch.nn.utils,
                "clip_grad_norm_",
                return_value=torch.tensor(5.0),
                autospec=True,
            ),
        ):
            fake_p = types.SimpleNamespace(grad=_FakeTpuGrad(torch.ones(2)))
            assert float(tpu.clip_grad_norm([fake_p], 1.0, fake_tpu)) == 5.0
            # Cached False path.
            assert float(tpu.clip_grad_norm([fake_p], 1.0, fake_tpu)) == 5.0

        tpu.TPU_CLIP_CACHE.clear()

        def _clip_boom(*_args: object) -> torch.Tensor:
            raise RuntimeError("clip boom")

        with (
            mock.patch.object(
                runtime, "compile_tpu_callable", return_value=_clip_boom, autospec=True
            ),
            mock.patch.object(
                torch.nn.utils,
                "clip_grad_norm_",
                return_value=torch.tensor(2.0),
                autospec=True,
            ),
        ):
            fake_p = types.SimpleNamespace(grad=_FakeTpuGrad(torch.ones(2)))
            assert float(tpu.clip_grad_norm([fake_p], 1.0, fake_tpu)) == 2.0
    finally:
        tpu.TPU_CLIP_CACHE.clear()


def test_adam_step_kernel_and_try_tpu_compiled_adam_step() -> None:
    # Direct AdamW (decoupled WD) and Adam (coupled WD + zero WD) kernel checks.
    p_w = torch.tensor([1.0, -1.0])
    g_w = torch.tensor([0.5, -0.5])
    m_w = torch.zeros_like(p_w)
    v_w = torch.zeros_like(p_w)
    s_w = torch.zeros(())
    lr_w = torch.tensor(0.1)
    tpu.adam_step_kernel(
        True,
        ((1, 0.9, 0.999, 1e-8, 0.01),),
        lr_w,
        p_w,
        g_w,
        m_w,
        v_w,
        s_w,
    )
    assert float(s_w.item()) == 1.0

    p_a = torch.tensor([1.0, -1.0])
    g_a = torch.tensor([0.5, -0.5])
    m_a = torch.zeros_like(p_a)
    v_a = torch.zeros_like(p_a)
    s_a = torch.zeros(())
    tpu.adam_step_kernel(
        False,
        ((1, 0.9, 0.999, 1e-8, 0.01),),
        lr_w,
        p_a,
        g_a,
        m_a,
        v_a,
        s_a,
    )
    assert not torch.allclose(p_a, p_w)

    p_0 = torch.tensor([1.0, -1.0])
    g_0 = torch.tensor([0.5, -0.5])
    m_0 = torch.zeros_like(p_0)
    v_0 = torch.zeros_like(p_0)
    s_0 = torch.zeros(())
    tpu.adam_step_kernel(
        False,
        ((1, 0.9, 0.999, 1e-8, 0.0),),
        lr_w,
        p_0,
        g_0,
        m_0,
        v_0,
        s_0,
    )
    assert float(s_0.item()) == 1.0

    fake_tpu = mock.create_autospec(torch.device, instance=True)
    fake_tpu.type = "tpu"
    cpu = torch.device("cpu")
    p = nn.Parameter(torch.ones(2))
    sgd = torch.optim.SGD([p], lr=0.01)
    assert tpu.try_tpu_compiled_adam_step(sgd, fake_tpu) is False

    opt_disabled = torch.optim.AdamW([p], lr=0.01)
    opt_disabled._stepcovnet_tpu_opt_disabled = True  # type: ignore[attr-defined]
    assert tpu.try_tpu_compiled_adam_step(opt_disabled, fake_tpu) is False

    real_hasattr = hasattr
    opt_no_compile = torch.optim.AdamW([p], lr=0.01)
    with mock.patch(
        "builtins.hasattr",
        side_effect=lambda o, n: (
            False if (o is torch and n == "compile") else real_hasattr(o, n)
        ),
        autospec=True,
    ):
        assert tpu.try_tpu_compiled_adam_step(opt_no_compile, fake_tpu) is False

    opt_amsgrad = torch.optim.AdamW([p], lr=0.01, amsgrad=True)
    assert tpu.try_tpu_compiled_adam_step(opt_amsgrad, fake_tpu) is False

    opt_empty = torch.optim.AdamW([p], lr=0.01)
    p.grad = None
    assert tpu.try_tpu_compiled_adam_step(opt_empty, fake_tpu) is True

    p.grad = torch.ones_like(p)
    assert tpu.try_tpu_compiled_adam_step(opt_empty, cpu) is False

    # Simulate a TPU AdamW optimizer state lifecycle on CPU.
    p_fake = torch.ones(2)
    p_fake.grad = torch.full((2,), 0.5)
    fake_opt = mock.create_autospec(torch.optim.AdamW, instance=True)
    fake_opt._stepcovnet_tpu_opt_disabled = False
    fake_opt.state = collections.defaultdict(dict)
    fake_opt.param_groups = [
        {
            "params": [p_fake],
            "betas": (0.9, 0.999),
            "eps": 1e-8,
            "weight_decay": 0.01,
            "lr": 0.01,
        }
    ]
    real_zeros = torch.zeros
    real_zeros_like = torch.zeros_like
    real_tensor = torch.tensor

    def _cpu_zeros(
        *args: object, device: object = None, **kwargs: object
    ) -> torch.Tensor:
        del device
        return real_zeros(*args, **kwargs)  # type: ignore[arg-type]

    def _cpu_zeros_like(t: torch.Tensor, **kwargs: object) -> torch.Tensor:
        return real_zeros_like(t, **kwargs)  # type: ignore[arg-type]

    def _cpu_tensor(
        data: object, device: object = None, **kwargs: object
    ) -> torch.Tensor:
        del device
        return real_tensor(data, **kwargs)  # type: ignore[arg-type]

    calls: list[int] = []

    def _compiled_adam(*args: object) -> None:
        calls.append(len(args))

    with (
        mock.patch.object(
            torch.Tensor,
            "device",
            new_callable=mock.PropertyMock,
            return_value=fake_tpu,
        ),
        mock.patch.object(torch, "zeros", side_effect=_cpu_zeros, autospec=True),
        mock.patch.object(
            torch, "zeros_like", side_effect=_cpu_zeros_like, autospec=True
        ),
        mock.patch.object(torch, "tensor", side_effect=_cpu_tensor, autospec=True),
        mock.patch.object(
            runtime, "compile_tpu_callable", return_value=_compiled_adam, autospec=True
        ),
    ):
        assert tpu.try_tpu_compiled_adam_step(fake_opt, fake_tpu) is True
        # Existing step tensor on wrong dtype + unchanged LR.
        fake_step = mock.create_autospec(torch.Tensor, instance=True)
        fake_step.device = fake_tpu
        fake_step.dtype = torch.float64
        fake_step.to.return_value = real_tensor(1.0, dtype=torch.float32)
        fake_opt.state[p_fake]["step"] = fake_step
        assert tpu.try_tpu_compiled_adam_step(fake_opt, fake_tpu) is True
        # Existing step tensor already float32 on matching device.
        assert tpu.try_tpu_compiled_adam_step(fake_opt, fake_tpu) is True
        # Non-tensor step + changed LR.
        fake_opt.state[p_fake]["step"] = 2
        fake_opt.param_groups[0]["lr"] = 0.02
        assert tpu.try_tpu_compiled_adam_step(fake_opt, fake_tpu) is True

    assert len(calls) == 4

    # Compile returning uncompiled kernel disables TPU optimizer.
    fake_opt2 = mock.create_autospec(torch.optim.AdamW, instance=True)
    fake_opt2._stepcovnet_tpu_opt_disabled = False
    fake_opt2.state = collections.defaultdict(dict)
    fake_opt2.param_groups = [
        {
            "params": [p_fake],
            "betas": (0.9, 0.999),
            "eps": 1e-8,
            "weight_decay": 0.0,
            "lr": 0.01,
        }
    ]
    with (
        mock.patch.object(
            torch.Tensor,
            "device",
            new_callable=mock.PropertyMock,
            return_value=fake_tpu,
        ),
        mock.patch.object(torch, "zeros", side_effect=_cpu_zeros, autospec=True),
        mock.patch.object(
            torch, "zeros_like", side_effect=_cpu_zeros_like, autospec=True
        ),
        mock.patch.object(torch, "tensor", side_effect=_cpu_tensor, autospec=True),
        mock.patch.object(
            runtime,
            "compile_tpu_callable",
            return_value=tpu.adam_step_kernel,
            autospec=True,
        ),
    ):
        assert tpu.try_tpu_compiled_adam_step(fake_opt2, fake_tpu) is False

    # Compiled step raising disables TPU optimizer cleanly.
    fake_opt3 = mock.create_autospec(torch.optim.AdamW, instance=True)
    fake_opt3._stepcovnet_tpu_opt_disabled = False
    fake_opt3.state = collections.defaultdict(dict)
    fake_opt3.param_groups = [
        {
            "params": [p_fake],
            "betas": (0.9, 0.999),
            "eps": 1e-8,
            "weight_decay": 0.0,
            "lr": 0.01,
        }
    ]

    def _adam_boom(*_args: object) -> None:
        raise RuntimeError("adam boom")

    with (
        mock.patch.object(
            torch.Tensor,
            "device",
            new_callable=mock.PropertyMock,
            return_value=fake_tpu,
        ),
        mock.patch.object(torch, "zeros", side_effect=_cpu_zeros, autospec=True),
        mock.patch.object(
            torch, "zeros_like", side_effect=_cpu_zeros_like, autospec=True
        ),
        mock.patch.object(torch, "tensor", side_effect=_cpu_tensor, autospec=True),
        mock.patch.object(
            runtime, "compile_tpu_callable", return_value=_adam_boom, autospec=True
        ),
    ):
        assert tpu.try_tpu_compiled_adam_step(fake_opt3, fake_tpu) is False


def test_optimizer_step_cpu_and_tpu_compiled_skip() -> None:
    cpu = torch.device("cpu")
    opt = mock.create_autospec(torch.optim.Optimizer, instance=True)
    tpu.optimizer_step(opt, cpu)
    opt.step.assert_called_once_with()

    fake_tpu = mock.create_autospec(torch.device, instance=True)
    fake_tpu.type = "tpu"
    # Empty AdamW grad list returns True from real try_tpu_compiled_adam_step without step().
    p = nn.Parameter(torch.ones(2))
    empty_adam = torch.optim.AdamW([p], lr=0.01)
    with (
        mock.patch.object(empty_adam, "step", autospec=True) as mock_step,
        mock.patch.object(runtime, "synchronize", autospec=True) as mock_sync,
    ):
        tpu.optimizer_step(empty_adam, fake_tpu, barrier=True, compile_tpu=True)
    mock_step.assert_not_called()
    mock_sync.assert_called_once_with(fake_tpu)
