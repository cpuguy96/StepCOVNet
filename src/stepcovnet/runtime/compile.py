"""Compilation, host RAM bounds, CPU state transfer, LR scheduling, and Adam checks."""

from __future__ import annotations

import contextlib
import math
import os
import pathlib
import tempfile
from collections.abc import Sequence
from typing import Any, cast

import torch
from torch import nn

from stepcovnet.runtime import device as device_mod


def get_system_ram_gib() -> float | None:
    """Return total Linux/POSIX host RAM in GiB from ``/proc/meminfo``, or None."""
    meminfo = pathlib.Path("/proc/meminfo")
    if not meminfo.is_file():
        return None
    try:
        for line in meminfo.read_text(encoding="utf-8", errors="ignore").splitlines():
            if line.startswith("MemTotal:"):
                parts = line.split()
                if len(parts) >= 2:
                    kb = int(parts[1])
                    return float(kb) / (1024.0 * 1024.0)
    except OSError:
        return None
    return None


def default_inductor_cache_dir() -> str:
    """Return a writable host-local directory for TorchInductor compile caches."""
    override = os.environ.get("STEPCOVNET_INDUCTOR_CACHE_DIR", "").strip()
    if override:
        return override
    content_dir = pathlib.Path("/content")
    if content_dir.is_dir() and os.access(content_dir, os.W_OK):
        return "/content/torchinductor_cache"
    return str(pathlib.Path(tempfile.gettempdir()) / "stepcovnet_torchinductor_cache")


def configure_inductor_cache_env(cache_dir: str | None = None) -> str:
    """Enable persistent TorchInductor FX/autograd caches when not disabled."""
    os.environ.setdefault("TORCHINDUCTOR_FX_GRAPH_CACHE", "1")
    os.environ.setdefault("TORCHINDUCTOR_AUTOGRAD_CACHE", "1")
    current = os.environ.get("TORCHINDUCTOR_CACHE_DIR", "").strip()
    if current:
        return current
    target = (cache_dir or "").strip() or default_inductor_cache_dir()
    try:
        pathlib.Path(target).mkdir(parents=True, exist_ok=True)
    except OSError:
        return ""
    os.environ["TORCHINDUCTOR_CACHE_DIR"] = target
    return target


def eager_compile_scope(
    *, enabled: bool = True
) -> contextlib.AbstractContextManager[Any]:
    """Context manager forcing eager execution for compiled submodules (e.g. eval)."""
    if not enabled:
        return contextlib.nullcontext()
    compiler_mod = getattr(torch, "compiler", None)
    set_stance = getattr(compiler_mod, "set_stance", None)
    if callable(set_stance):
        return cast(contextlib.AbstractContextManager[Any], set_stance("force_eager"))
    return contextlib.nullcontext()


def mark_dynamic_dims(
    tensor: object,
    dims: int | tuple[int, ...] | list[int],
) -> None:
    """Mark variable batch/sequence dims dynamic before entering compiled frames."""
    if tensor is None or not isinstance(tensor, torch.Tensor):
        return
    if torch.compiler.is_compiling():
        return
    if getattr(tensor.device, "type", "") in ("xla", "tpu"):
        return
    dynamo_mod = getattr(torch, "_dynamo", None)
    maybe_mark = getattr(dynamo_mod, "maybe_mark_dynamic", None)
    if not callable(maybe_mark):
        return
    dim_list = (dims,) if isinstance(dims, int) else tuple(dims)
    ndim = int(tensor.ndim)
    for dim in dim_list:
        dim_idx = dim if dim >= 0 else ndim + dim
        if 0 <= dim_idx < ndim:
            maybe_mark(tensor, dim_idx)


def configure_inductor_for_host() -> int | None:
    """Enable Inductor graph caches and cap compile threads on low-RAM hosts."""
    configure_inductor_cache_env()
    try:
        import torch._inductor.config as inductor_config  # noqa: PLC0415

        if os.environ.get(
            "TORCHINDUCTOR_FX_GRAPH_CACHE", "1"
        ).strip() != "0" and hasattr(inductor_config, "fx_graph_cache"):
            inductor_config.fx_graph_cache = True
        if os.environ.get(
            "TORCHINDUCTOR_AUTOGRAD_CACHE", "1"
        ).strip() != "0" and hasattr(inductor_config, "autograd_cache"):
            cast(Any, inductor_config).autograd_cache = True
        # Inductor NCHW->NHWC layout optimization is meant to stay off on dynamic shapes,
        # yet Conv1d+SDPA blocks can trigger _aot_stage2b_bw_compile stride checks that
        # specialize symbolic sequence dims to constants and cause per-length recompiles.
        if os.environ.get(
            "TORCHINDUCTOR_LAYOUT_OPTIMIZATION", ""
        ).strip() != "1" and hasattr(inductor_config, "layout_optimization"):
            inductor_config.layout_optimization = False
        triton_cfg = getattr(inductor_config, "triton", None)
        if triton_cfg is not None and hasattr(triton_cfg, "mix_order_reduction"):
            cast(Any, triton_cfg).mix_order_reduction = False
    except Exception:  # noqa: BLE001
        inductor_config = None

    mem_gib = device_mod.resolve_facade_attr("get_system_ram_gib", get_system_ram_gib)()
    if mem_gib is None or mem_gib > 36.0:
        return None
    max_threads = 2 if mem_gib <= 20.0 else 4
    try:
        if inductor_config is None:
            import torch._inductor.config as inductor_config  # noqa: PLC0415

        current = int(getattr(inductor_config, "compile_threads", max_threads))
        if current > max_threads:
            inductor_config.compile_threads = max_threads
            return max_threads
        return current
    except Exception:  # noqa: BLE001
        return None


def compile_for_device(
    model: nn.Module,
    device: torch.device,
    *,
    enable: bool = False,
    dynamic: bool | None = None,
    mode: str | None = None,
) -> nn.Module:
    """Apply graph compilation matched to ``device``."""
    if device_mod.resolve_facade_attr("is_xla_device", device_mod.is_xla_device)(
        device
    ) or not hasattr(torch, "compile"):
        return model
    if device.type == "tpu":
        return torch.compile(model, backend="tpu")  # type: ignore[return-value]
    if enable:
        device_mod.resolve_facade_attr(
            "configure_inductor_for_host", configure_inductor_for_host
        )()
        compile_kwargs: dict[str, Any] = {}
        if dynamic is not None:
            compile_kwargs["dynamic"] = bool(dynamic)
        if mode is not None:
            compile_kwargs["mode"] = str(mode)
        return torch.compile(model, **compile_kwargs)  # type: ignore[return-value]
    return model


def to_cpu_state(obj: Any) -> Any:
    """Recursively detach and move tensor leaves in ``obj`` to CPU."""
    if isinstance(obj, torch.Tensor):
        return obj.detach().cpu()
    if isinstance(obj, dict):
        return {k: to_cpu_state(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [to_cpu_state(v) for v in obj]
    if isinstance(obj, tuple):
        return tuple(to_cpu_state(v) for v in obj)
    return obj


def compute_warmup_cosine_lr(
    step: int,
    *,
    peak_lr: float,
    min_lr: float,
    warmup_steps: int,
    total_steps: int,
) -> float:
    """Compute step-level linear warmup + cosine decay learning rate."""
    current = max(0, int(step))
    if warmup_steps > 0 and current < warmup_steps:
        progress = current / float(warmup_steps)
        return float(min_lr + (peak_lr - min_lr) * progress)
    decay_steps = max(1, int(total_steps) - int(warmup_steps))
    decay_step = min(max(0, current - int(warmup_steps)), decay_steps)
    cosine = 0.5 * (1.0 + math.cos(math.pi * decay_step / float(decay_steps)))
    return float(min_lr + (peak_lr - min_lr) * cosine)


def supports_fused_adam(params: Sequence[nn.Parameter]) -> bool:
    """Return whether fused CUDA ``Adam`` / ``AdamW`` kernels can optimize ``params``."""
    return bool(params) and all(
        param.is_cuda and param.is_floating_point() for param in params
    )


__all__ = [
    "compile_for_device",
    "compute_warmup_cosine_lr",
    "configure_inductor_for_host",
    "get_system_ram_gib",
    "supports_fused_adam",
    "to_cpu_state",
]
