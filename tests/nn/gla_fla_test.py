from __future__ import annotations

import builtins
import importlib.util
import types

import pytest
import torch

from stepcovnet.nn import gla_fla


def _fake_chunk_gla_ref(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    *,
    scale: float,
) -> tuple[torch.Tensor, None]:
    """Exact BLHD step-by-step GLA recurrence matching ``fla.ops.gla.chunk_gla``."""
    b, seq_len, h, d_h = q.shape
    state = torch.zeros((b, h, d_h, d_h), device=q.device, dtype=torch.float32)
    outs = []
    for t in range(seq_len):
        a_t = torch.exp(g[:, t, :, :].float())
        kv_t = torch.matmul(
            k[:, t, :, :].float().unsqueeze(-1), v[:, t, :, :].float().unsqueeze(-2)
        )
        state = state * a_t.unsqueeze(-1) + kv_t
        o_t = torch.matmul(
            (q[:, t, :, :].float() * scale).unsqueeze(-2), state
        ).squeeze(-2)
        outs.append(o_t.to(v.dtype))
    return torch.stack(outs, dim=1), None


def test_gla_fla_capability_gates_and_helpers(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify public capability gates, tensor coercion, and BLHD->BHLD helper."""
    monkeypatch.delenv("STEPCOVNET_DISABLE_FLA_GLA", raising=False)
    cpu_dev = torch.device("cpu")
    cuda_dev = torch.device("cuda", 0)

    assert gla_fla.fla_gla_eligible(cpu_dev, 32, 32, "cpu", torch.float16) is False
    assert (
        gla_fla.min_fla_shared_mem_bytes(32, torch.float16)
        == gla_fla.MIN_FLA_SHARED_MEM_BYTES_DH32_FP16
    )
    assert (
        gla_fla.min_fla_shared_mem_bytes(64, torch.float16)
        == gla_fla.MIN_FLA_SHARED_MEM_BYTES_DEFAULT
    )
    assert (
        gla_fla.min_fla_shared_mem_bytes(32, torch.bfloat16)
        == gla_fla.MIN_FLA_SHARED_MEM_BYTES_DEFAULT
    )

    t_nc = torch.randn(2, 4, 3, 16, dtype=torch.float32).transpose(1, 2)
    assert not t_nc.is_contiguous()
    t_bf = gla_fla.as_fla_tensor(t_nc, torch.bfloat16)
    assert t_bf.dtype == torch.bfloat16 and t_bf.is_contiguous()
    assert gla_fla.as_fla_tensor(t_bf, torch.bfloat16) is t_bf

    q = torch.randn(2, 5, 2, 16)
    k = torch.randn(2, 5, 2, 16)
    v = torch.randn(2, 5, 2, 16)
    la = -torch.rand(2, 5, 2, 16)
    q_bf, k_bf, v_bf, la_bf = gla_fla.blhd_to_bhld_fallback(
        q, k, v, la, head_dim=16, compute_dtype=torch.bfloat16
    )
    assert q_bf.shape == (2, 2, 5, 16) and q_bf.dtype == torch.bfloat16
    assert k_bf.dtype == torch.bfloat16 and v_bf.dtype == torch.bfloat16
    assert la_bf.shape == (2, 2, 5, 16)
    q_f32, k_f32, v_f32, la_f32 = gla_fla.blhd_to_bhld_fallback(
        q, k, v, la, head_dim=16, compute_dtype=torch.float32
    )
    assert q_f32.dtype == torch.float32 and k_f32.dtype == torch.float32
    assert v_f32.dtype == torch.float32 and la_f32.dtype == torch.float32

    shmem_limit = [48 * 1024]
    monkeypatch.setattr(
        torch.cuda,
        "get_device_properties",
        lambda _idx: types.SimpleNamespace(
            shared_memory_per_block_optin=shmem_limit[0]
        ),
    )

    class _FakeFlaGla:
        @staticmethod
        def chunk_gla(
            qt: torch.Tensor,
            kt: torch.Tensor,
            vt: torch.Tensor,
            gt: torch.Tensor,
            *,
            scale: float,
        ) -> tuple[torch.Tensor, None]:
            return _fake_chunk_gla_ref(qt, kt, vt, gt, scale=scale)

    orig_fla = gla_fla._fla_gla
    orig_disabled = gla_fla.is_runtime_disabled()
    orig_cache = gla_fla._CUDA_SHARED_MEM_CACHE
    try:
        gla_fla._fla_gla = _FakeFlaGla
        gla_fla.set_runtime_disabled(False)
        gla_fla._CUDA_SHARED_MEM_CACHE = {}

        assert (
            gla_fla.fla_gla_eligible(cuda_dev, 16, 32, "cuda", torch.float16) is False
        )
        gla_fla._CUDA_SHARED_MEM_CACHE.clear()
        shmem_limit[0] = 64 * 1024
        assert gla_fla.fla_gla_eligible(cuda_dev, 16, 32, "cuda", torch.float16) is True
        assert (
            gla_fla.fla_gla_eligible(cuda_dev, 16, 64, "cuda", torch.float16) is False
        )
        assert (
            gla_fla.fla_gla_eligible(cuda_dev, 16, 32, "cuda", torch.bfloat16) is False
        )
        gla_fla._CUDA_SHARED_MEM_CACHE.clear()
        shmem_limit[0] = 80 * 1024
        assert gla_fla.fla_gla_eligible(cuda_dev, 16, 64, "cuda", torch.float16) is True
        assert (
            gla_fla.fla_gla_eligible(cuda_dev, 16, 32, "cuda", torch.bfloat16) is True
        )

        # Guards: fp32, seq_len <= 1, head_dim < 16, odd head_dim, kill-switch.
        assert (
            gla_fla.fla_gla_eligible(cuda_dev, 16, 32, "cuda", torch.float32) is False
        )
        assert gla_fla.fla_gla_eligible(cuda_dev, 1, 32, "cuda", torch.float16) is False
        assert gla_fla.fla_gla_eligible(cuda_dev, 16, 8, "cuda", torch.float16) is False
        assert (
            gla_fla.fla_gla_eligible(cuda_dev, 16, 31, "cuda", torch.float16) is False
        )
        monkeypatch.setenv("STEPCOVNET_DISABLE_FLA_GLA", "1")
        assert (
            gla_fla.fla_gla_eligible(cuda_dev, 16, 32, "cuda", torch.float16) is False
        )
        monkeypatch.delenv("STEPCOVNET_DISABLE_FLA_GLA")

        # Direct scan success and fallback error classification.
        o_ok = gla_fla.try_run_fla_gla_scan(q, k, v, la, head_dim=16)
        assert o_ok is not None and o_ok.shape == q.shape
        assert gla_fla.is_fla_fallback_error(RuntimeError("boom")) is True
        triton_err = type("TritonError", (Exception,), {"__module__": "triton.errors"})
        oom_err = type(
            "OutOfResources", (triton_err,), {"__module__": "triton.runtime.errors"}
        )
        comp_err = type(
            "CompilationError", (triton_err,), {"__module__": "triton.compiler.errors"}
        )
        assert gla_fla.is_fla_fallback_error(oom_err("oom")) is True
        assert gla_fla.is_fla_fallback_error(comp_err("compile")) is True
        assert gla_fla.is_fla_fallback_error(ValueError("bug")) is False

        for exc in (RuntimeError("rt"), oom_err("oom"), comp_err("compile")):
            gla_fla.set_runtime_disabled(False)

            class _Broken:
                @staticmethod
                def chunk_gla(
                    *_a: object, _exc: Exception = exc, **_kw: object
                ) -> tuple[torch.Tensor, None]:
                    raise _exc

            gla_fla._fla_gla = _Broken
            assert gla_fla.try_run_fla_gla_scan(q, k, v, la, head_dim=16) is None
            assert gla_fla.is_runtime_disabled() is True

        gla_fla.set_runtime_disabled(False)

        class _Bug:
            @staticmethod
            def chunk_gla(*_a: object, **_kw: object) -> tuple[torch.Tensor, None]:
                raise ValueError("programmer bug")

        gla_fla._fla_gla = _Bug
        with pytest.raises(ValueError, match="programmer bug"):
            gla_fla.try_run_fla_gla_scan(q, k, v, la, head_dim=16)
        assert gla_fla.is_runtime_disabled() is False
    finally:
        gla_fla._fla_gla = orig_fla
        gla_fla.set_runtime_disabled(orig_disabled)
        gla_fla._CUDA_SHARED_MEM_CACHE = orig_cache


def test_gla_fla_optional_import_guard_and_shmem_cache(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Exercise lazy ImportError caching and CUDA shared-memory probe cache."""
    orig_import = builtins.__import__

    def _no_fla_import(name: str, *args: object, **kwargs: object) -> object:
        if name == "fla" or name.startswith("fla."):
            raise ImportError("simulated missing fla")
        return orig_import(name, *args, **kwargs)  # type: ignore[arg-type]

    builtins.__import__ = _no_fla_import  # type: ignore[assignment]
    try:
        spec = importlib.util.spec_from_file_location(
            "_stepcovnet_gla_fla_missing_probe", gla_fla.__file__
        )
        assert spec is not None and spec.loader is not None
        probe = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(probe)
        assert probe._fla_gla is probe._FLA_UNRESOLVED
        assert probe.get_fla_gla() is None
        assert probe.get_fla_gla() is None
    finally:
        builtins.__import__ = orig_import

    orig_cache = gla_fla._CUDA_SHARED_MEM_CACHE
    gla_fla._CUDA_SHARED_MEM_CACHE = {}
    try:
        fake_props = types.SimpleNamespace(shared_memory_per_block_optin=98304)
        monkeypatch.setattr(
            torch.cuda, "get_device_properties", lambda _idx: fake_props
        )
        dev0 = torch.device("cuda", 0)
        assert gla_fla.cuda_shared_memory_per_block(dev0) == 98304
        assert gla_fla.cuda_shared_memory_per_block(dev0) == 98304

        def _boom(_idx: int) -> object:
            raise RuntimeError("no cuda")

        monkeypatch.setattr(torch.cuda, "get_device_properties", _boom)
        assert gla_fla.cuda_shared_memory_per_block(torch.device("cuda", 1)) == 0
    finally:
        gla_fla._CUDA_SHARED_MEM_CACHE = orig_cache
