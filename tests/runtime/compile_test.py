from __future__ import annotations

import importlib
import os
import pathlib
from types import SimpleNamespace
from unittest import mock

import pytest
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

    # Cover partial-arg import branches in _patch_inductor_dynamic_conv_backward.
    prev_patched = compile_mod._CONV_BWD_LOWERING_PATCHED
    try:
        compile_mod._CONV_BWD_LOWERING_PATCHED = False
        with mock.patch.object(
            importlib, "import_module", return_value=_FakeLowering, autospec=True
        ):
            assert (
                compile_mod._patch_inductor_dynamic_conv_backward(
                    conv_mod=_FakeConvMod, lowering_mod=None
                )
                is True
            )
        compile_mod._CONV_BWD_LOWERING_PATCHED = False
        with mock.patch.object(
            importlib, "import_module", return_value=_FakeConvMod, autospec=True
        ):
            assert (
                compile_mod._patch_inductor_dynamic_conv_backward(
                    conv_mod=None, lowering_mod=_FakeLowering
                )
                is True
            )
    finally:
        compile_mod._CONV_BWD_LOWERING_PATCHED = prev_patched


def test_get_system_ram_gib_and_inductor_cache_env(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    with mock.patch.object(pathlib.Path, "is_file", return_value=False, autospec=True):
        assert compile_mod.get_system_ram_gib() is None
    with (
        mock.patch.object(pathlib.Path, "is_file", return_value=True, autospec=True),
        mock.patch.object(
            pathlib.Path,
            "read_text",
            return_value="MemTotal: 16777216 kB\n",
            autospec=True,
        ),
    ):
        assert compile_mod.get_system_ram_gib() == pytest.approx(16.0)
    with (
        mock.patch.object(pathlib.Path, "is_file", return_value=True, autospec=True),
        mock.patch.object(
            pathlib.Path,
            "read_text",
            return_value="MemTotal:\nOther: 123\n",
            autospec=True,
        ),
    ):
        assert compile_mod.get_system_ram_gib() is None
    with (
        mock.patch.object(pathlib.Path, "is_file", return_value=True, autospec=True),
        mock.patch.object(
            pathlib.Path, "read_text", side_effect=OSError("boom"), autospec=True
        ),
    ):
        assert compile_mod.get_system_ram_gib() is None

    monkeypatch.setenv("STEPCOVNET_INDUCTOR_CACHE_DIR", str(tmp_path / "override"))
    assert compile_mod.default_inductor_cache_dir() == str(tmp_path / "override")

    monkeypatch.delenv("STEPCOVNET_INDUCTOR_CACHE_DIR", raising=False)
    with (
        mock.patch.object(pathlib.Path, "is_dir", return_value=True, autospec=True),
        mock.patch.object(os, "access", return_value=True, autospec=True),
    ):
        assert (
            compile_mod.default_inductor_cache_dir() == "/content/torchinductor_cache"
        )

    with mock.patch.object(pathlib.Path, "is_dir", return_value=False, autospec=True):
        assert (
            "stepcovnet_torchinductor_cache" in compile_mod.default_inductor_cache_dir()
        )

    monkeypatch.delenv("TORCHINDUCTOR_CACHE_DIR", raising=False)
    with mock.patch.object(
        pathlib.Path, "mkdir", side_effect=OSError("ro"), autospec=True
    ):
        assert compile_mod.configure_inductor_cache_env(str(tmp_path / "fail")) == ""


def test_eager_scope_and_mark_dynamic_disabled() -> None:
    with compile_mod.eager_compile_scope(enabled=False):
        pass
    with (
        mock.patch.object(torch, "compiler", SimpleNamespace(), create=True),
        compile_mod.eager_compile_scope(enabled=True),
    ):
        pass
    prev_dynamo = torch._dynamo
    try:
        torch._dynamo = SimpleNamespace()  # type: ignore[assignment]
        compile_mod.mark_dynamic_dims(torch.zeros(2, 2), 0)
    finally:
        torch._dynamo = prev_dynamo


def test_configure_inductor_for_host_edge_branches(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("TORCHINDUCTOR_CACHE_DIR", str(tmp_path / "icache"))
    monkeypatch.setenv("TORCHINDUCTOR_FX_GRAPH_CACHE", "0")
    monkeypatch.setenv("TORCHINDUCTOR_AUTOGRAD_CACHE", "0")
    monkeypatch.setenv("TORCHINDUCTOR_LAYOUT_OPTIMIZATION", "1")

    # Exercise public configure_inductor_for_host() triggering dynamic conv patch import.
    prev_patched = compile_mod._CONV_BWD_LOWERING_PATCHED
    try:
        compile_mod._CONV_BWD_LOWERING_PATCHED = False
        with (
            mock.patch.object(
                importlib,
                "import_module",
                side_effect=ImportError("no inductor"),
                autospec=True,
            ),
            mock.patch.object(
                runtime, "get_system_ram_gib", return_value=128.0, autospec=True
            ),
        ):
            assert compile_mod.configure_inductor_for_host() is None

        compile_mod._CONV_BWD_LOWERING_PATCHED = False
        with (
            mock.patch.object(
                importlib,
                "import_module",
                return_value=SimpleNamespace(),
                autospec=True,
            ),
            mock.patch.object(
                runtime, "get_system_ram_gib", return_value=128.0, autospec=True
            ),
        ):
            assert compile_mod.configure_inductor_for_host() is None
    finally:
        compile_mod._CONV_BWD_LOWERING_PATCHED = prev_patched

    # Config with triton=None and compile_threads already <= max_threads (4 on 24 GiB).
    cfg_ok = SimpleNamespace(
        compile_threads=2,
        fx_graph_cache=False,
        autograd_cache=False,
        layout_optimization=True,
        triton=None,
    )
    with mock.patch.object(
        runtime, "get_system_ram_gib", return_value=24.0, autospec=True
    ):
        assert compile_mod.configure_inductor_for_host(inductor_config=cfg_ok) == 2

    # Config raising on attribute assignment falls through to real import + RAM cap.
    class _BrokenCfg:
        @property
        def fx_graph_cache(self) -> bool:
            return False

        @fx_graph_cache.setter
        def fx_graph_cache(self, _val: bool) -> None:
            raise RuntimeError("locked")

    monkeypatch.setenv("TORCHINDUCTOR_FX_GRAPH_CACHE", "1")
    with mock.patch.object(
        runtime, "get_system_ram_gib", return_value=16.0, autospec=True
    ):
        res = compile_mod.configure_inductor_for_host(inductor_config=_BrokenCfg())
    assert res is None or isinstance(res, int)

    # Non-numeric compile_threads falls back cleanly to None.
    cfg_bad_threads = SimpleNamespace(compile_threads="not-an-int")
    with mock.patch.object(
        runtime, "get_system_ram_gib", return_value=16.0, autospec=True
    ):
        assert (
            compile_mod.configure_inductor_for_host(inductor_config=cfg_bad_threads)
            is None
        )


def test_compile_for_device_xla_tpu_and_cuda_options() -> None:
    net = nn.Linear(2, 2)
    fake_xla = mock.create_autospec(torch.device, instance=True)
    fake_xla.type = "xla"
    assert compile_mod.compile_for_device(net, fake_xla, enable=True) is net

    fake_tpu = mock.create_autospec(torch.device, instance=True)
    fake_tpu.type = "tpu"
    compiled = nn.Linear(2, 2)
    with mock.patch.object(
        torch, "compile", return_value=compiled, autospec=True
    ) as mock_compile:
        assert compile_mod.compile_for_device(net, fake_tpu, enable=False) is compiled
    mock_compile.assert_called_once_with(net, backend="tpu")

    with (
        mock.patch.object(
            runtime, "configure_inductor_for_host", return_value=None, autospec=True
        ),
        mock.patch.object(
            torch, "compile", return_value=compiled, autospec=True
        ) as mock_compile,
    ):
        assert (
            compile_mod.compile_for_device(
                net, torch.device("cpu"), enable=True, dynamic=True, mode="default"
            )
            is compiled
        )
        assert (
            compile_mod.compile_for_device(net, torch.device("cpu"), enable=True)
            is compiled
        )
    assert mock_compile.call_args_list[0].kwargs == {"dynamic": True, "mode": "default"}
    assert mock_compile.call_args_list[1].kwargs == {}
