from __future__ import annotations

import builtins
import pathlib
import sys
import types
from unittest import mock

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


def test_create_summary_writer_roundtrip(tmp_path: pathlib.Path) -> None:
    log_dir = tmp_path / "tb_logs"
    writer = device_mod.create_summary_writer(log_dir)
    try:
        writer.add_scalar("loss", 1.0, 0)
        writer.flush()
    finally:
        writer.close()
    assert log_dir.is_dir()


def test_is_native_tpu_available_error_and_fallback_branches(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    real_import = builtins.__import__

    def _boom_import(name: str, *args: object, **kwargs: object) -> object:
        if name == "torch_tpu":
            raise RuntimeError("tpu init boom")
        return real_import(name, *args, **kwargs)  # type: ignore[arg-type]

    def _hide_tpu_hasattr(obj: object, name: str) -> bool:
        if obj is torch and name == "tpu":
            return False
        return hasattr(obj, name)

    with (
        mock.patch.object(
            runtime.importlib.util, "find_spec", return_value=object(), autospec=True
        ),
        mock.patch.object(
            builtins, "__import__", side_effect=_boom_import, autospec=True
        ),
        mock.patch.object(runtime, "hasattr", _hide_tpu_hasattr, create=True),
    ):
        assert device_mod.is_native_tpu_available() is False

    fake_acc_off = types.SimpleNamespace(
        is_available=lambda: False,
        current_accelerator=lambda: None,
    )
    fake_tpu_plain = types.SimpleNamespace()
    monkeypatch.setattr(torch, "tpu", fake_tpu_plain, raising=False)
    monkeypatch.setattr(torch, "accelerator", fake_acc_off, raising=False)
    assert device_mod.is_native_tpu_available() is False

    def _acc_boom() -> bool:
        raise RuntimeError("acc boom")

    monkeypatch.setattr(
        torch,
        "accelerator",
        types.SimpleNamespace(is_available=_acc_boom),
        raising=False,
    )
    assert device_mod.is_native_tpu_available() is False

    # No accelerator, fallback to torch.tpu.is_available() (True, raises, missing).
    monkeypatch.setattr(torch, "accelerator", None, raising=False)
    monkeypatch.setattr(
        torch, "tpu", types.SimpleNamespace(is_available=lambda: True), raising=False
    )
    assert device_mod.is_native_tpu_available() is True

    def _tpu_boom() -> bool:
        raise RuntimeError("tpu boom")

    monkeypatch.setattr(
        torch, "tpu", types.SimpleNamespace(is_available=_tpu_boom), raising=False
    )
    assert device_mod.is_native_tpu_available() is False

    monkeypatch.setattr(
        torch,
        "accelerator",
        types.SimpleNamespace(is_available=lambda: True),
        raising=False,
    )
    monkeypatch.setattr(
        torch, "tpu", types.SimpleNamespace(is_available=lambda: True), raising=False
    )
    assert device_mod.is_native_tpu_available() is True

    monkeypatch.setattr(
        torch,
        "accelerator",
        types.SimpleNamespace(
            is_available=lambda: True, current_accelerator=lambda: None
        ),
        raising=False,
    )
    assert device_mod.is_native_tpu_available() is True

    monkeypatch.setattr(torch, "accelerator", None, raising=False)
    monkeypatch.setattr(torch, "tpu", types.SimpleNamespace(), raising=False)
    assert device_mod.is_native_tpu_available() is False


def test_get_xla_device_missing_and_legacy_fallback(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    with (
        mock.patch.object(
            runtime.importlib.util, "find_spec", return_value=None, autospec=True
        ),
        pytest.raises(RuntimeError, match="torch_xla is not installed"),
    ):
        device_mod.get_xla_device()

    fake_xla = mock.create_autospec(torch.device, instance=True)
    fake_xla.type = "xla"
    fake_xla_mod = types.ModuleType("torch_xla")
    fake_core_mod = types.ModuleType("torch_xla.core")
    fake_xm_mod = types.ModuleType("torch_xla.core.xla_model")
    fake_xm_mod.xla_device = lambda: fake_xla  # type: ignore[attr-defined]

    monkeypatch.setitem(sys.modules, "torch_xla", fake_xla_mod)
    monkeypatch.setitem(sys.modules, "torch_xla.core", fake_core_mod)
    monkeypatch.setitem(sys.modules, "torch_xla.core.xla_model", fake_xm_mod)
    with mock.patch.object(
        runtime.importlib.util, "find_spec", return_value=object(), autospec=True
    ):
        assert device_mod.get_xla_device() is fake_xla


def test_resolve_device_priority_and_explicit_fallbacks(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fake_tpu_dev = mock.create_autospec(torch.device, instance=True)
    fake_tpu_dev.type = "tpu"
    fake_xla = mock.create_autospec(torch.device, instance=True)
    fake_xla.type = "xla"
    fake_xla_mod = types.ModuleType("torch_xla")
    fake_xla_mod.device = lambda: fake_xla  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "torch_xla", fake_xla_mod)
    monkeypatch.setenv("PJRT_DEVICE", "TPU")

    real_device = torch.device

    class _FakeDeviceCls:
        def __new__(cls, spec: object) -> torch.device:
            if isinstance(spec, str) and spec.startswith("tpu"):
                return fake_tpu_dev
            return real_device(spec)  # type: ignore[arg-type]

    with (
        mock.patch.object(torch, "device", _FakeDeviceCls),
        mock.patch.object(
            runtime, "is_native_tpu_available", return_value=True, autospec=True
        ),
        mock.patch.object(
            runtime.importlib.util, "find_spec", return_value=None, autospec=True
        ),
    ):
        assert device_mod.resolve_device("tpu").type == "tpu"
        assert device_mod.resolve_device("xla").type == "tpu"

    with (
        mock.patch.object(torch, "device", _FakeDeviceCls),
        mock.patch.object(
            runtime, "is_native_tpu_available", return_value=False, autospec=True
        ),
        mock.patch.object(
            runtime.importlib.util, "find_spec", return_value=None, autospec=True
        ),
    ):
        with pytest.raises(RuntimeError, match="neither torch_tpu nor torch_xla"):
            device_mod.resolve_device("tpu")
        with pytest.raises(RuntimeError, match="neither torch_xla nor torch_tpu"):
            device_mod.resolve_device("xla")

    # Auto priority: CUDA -> TPU -> XLA -> MPS -> CPU.
    with mock.patch.object(
        torch.cuda, "is_available", return_value=True, autospec=True
    ):
        assert device_mod.resolve_device("auto").type == "cuda"

    with (
        mock.patch.object(torch, "device", _FakeDeviceCls),
        mock.patch.object(
            torch.cuda, "is_available", return_value=False, autospec=True
        ),
        mock.patch.object(
            runtime, "is_native_tpu_available", return_value=True, autospec=True
        ),
    ):
        assert device_mod.resolve_device(None).type == "tpu"

    with (
        mock.patch.object(
            torch.cuda, "is_available", return_value=False, autospec=True
        ),
        mock.patch.object(
            runtime, "is_native_tpu_available", return_value=False, autospec=True
        ),
        mock.patch.object(
            runtime, "is_xla_available", return_value=True, autospec=True
        ),
        mock.patch.object(
            runtime.importlib.util, "find_spec", return_value=object(), autospec=True
        ),
    ):
        assert device_mod.resolve_device("auto") is fake_xla

    with (
        mock.patch.object(
            torch.cuda, "is_available", return_value=False, autospec=True
        ),
        mock.patch.object(
            runtime, "is_native_tpu_available", return_value=False, autospec=True
        ),
        mock.patch.object(
            runtime, "is_xla_available", return_value=False, autospec=True
        ),
        mock.patch.object(
            torch.backends.mps, "is_available", return_value=True, autospec=True
        ),
    ):
        assert device_mod.resolve_device("auto").type == "mps"

    with (
        mock.patch.object(
            torch.cuda, "is_available", return_value=False, autospec=True
        ),
        mock.patch.object(
            runtime, "is_native_tpu_available", return_value=False, autospec=True
        ),
        mock.patch.object(
            runtime, "is_xla_available", return_value=False, autospec=True
        ),
        mock.patch.object(
            torch.backends.mps, "is_available", return_value=False, autospec=True
        ),
    ):
        assert device_mod.resolve_device("auto").type == "cpu"


def test_set_seed_cuda_tpu_and_xla(monkeypatch: pytest.MonkeyPatch) -> None:
    tpu_seeds: list[int] = []
    xla_seeds: list[int] = []
    monkeypatch.setattr(
        torch,
        "tpu",
        types.SimpleNamespace(manual_seed_all=lambda s: tpu_seeds.append(int(s))),
        raising=False,
    )
    with (
        mock.patch.object(torch.cuda, "is_available", return_value=True, autospec=True),
        mock.patch.object(
            torch.cuda, "manual_seed_all", autospec=True
        ) as mock_cuda_seed,
        mock.patch.object(
            runtime, "is_native_tpu_available", return_value=True, autospec=True
        ),
    ):
        device_mod.set_seed(42)
    mock_cuda_seed.assert_called_with(42)
    assert tpu_seeds == [42]

    # Native TPU without manual_seed_all is tolerated cleanly.
    monkeypatch.setattr(torch, "tpu", types.SimpleNamespace(), raising=False)
    with (
        mock.patch.object(
            torch.cuda, "is_available", return_value=False, autospec=True
        ),
        mock.patch.object(
            runtime, "is_native_tpu_available", return_value=True, autospec=True
        ),
    ):
        device_mod.set_seed(99)

    fake_xm = types.ModuleType("torch_xla.core.xla_model")
    fake_xm.set_rng_state = lambda s: xla_seeds.append(int(s))  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "torch_xla", types.ModuleType("torch_xla"))
    monkeypatch.setitem(
        sys.modules, "torch_xla.core", types.ModuleType("torch_xla.core")
    )
    monkeypatch.setitem(sys.modules, "torch_xla.core.xla_model", fake_xm)
    with (
        mock.patch.object(
            torch.cuda, "is_available", return_value=False, autospec=True
        ),
        mock.patch.object(
            runtime, "is_native_tpu_available", return_value=False, autospec=True
        ),
        mock.patch.object(
            runtime, "is_xla_available", return_value=True, autospec=True
        ),
    ):
        device_mod.set_seed(7)
    assert xla_seeds == [7]


def test_resolve_amp_dtype_cuda_and_configure_cuda_no_benchmark() -> None:
    cuda_dev = torch.device("cuda", 0)
    with (
        mock.patch.object(
            torch.cuda, "get_device_capability", return_value=(8, 0), autospec=True
        ),
        mock.patch.object(
            torch.cuda, "is_bf16_supported", return_value=True, autospec=True
        ),
    ):
        assert device_mod.resolve_amp_dtype("bf16", cuda_dev) == torch.bfloat16
        assert device_mod.resolve_amp_dtype("fp16", cuda_dev) == torch.float16
        assert device_mod.resolve_amp_dtype("auto", cuda_dev) == torch.bfloat16

    with (
        mock.patch.object(
            torch.cuda, "get_device_capability", return_value=(7, 5), autospec=True
        ),
        mock.patch.object(
            torch.cuda, "is_bf16_supported", return_value=False, autospec=True
        ),
    ):
        assert device_mod.resolve_amp_dtype("bf16", cuda_dev) == torch.float16
        assert device_mod.resolve_amp_dtype("auto", cuda_dev) == torch.float16

    orig_bench = torch.backends.cudnn.benchmark
    orig_matmul = torch.backends.cuda.matmul.allow_tf32
    orig_cudnn = torch.backends.cudnn.allow_tf32
    try:
        with (
            mock.patch.object(
                torch.cuda, "is_available", return_value=True, autospec=True
            ),
            mock.patch.object(
                torch.cuda, "get_device_capability", return_value=(8, 0), autospec=True
            ),
        ):
            assert (
                device_mod.configure_cuda_performance(
                    cuda_dev, allow_tf32=False, cudnn_benchmark=False
                )
                is False
            )
    finally:
        torch.backends.cudnn.benchmark = orig_bench
        torch.backends.cuda.matmul.allow_tf32 = orig_matmul
        torch.backends.cudnn.allow_tf32 = orig_cudnn
