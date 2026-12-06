"""Compilation, host RAM bounds, CPU state transfer, LR scheduling, and Adam checks."""

from __future__ import annotations

import math
import pathlib
from collections.abc import Sequence
from typing import Any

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


def configure_inductor_for_host() -> int | None:
    """Cap TorchInductor compile worker count on constrained-RAM hosts."""
    mem_gib = device_mod.resolve_facade_attr("get_system_ram_gib", get_system_ram_gib)()
    if mem_gib is None or mem_gib > 36.0:
        return None
    max_threads = 2 if mem_gib <= 20.0 else 4
    try:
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
