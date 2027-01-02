"""Compilation, host RAM bounds, CPU state transfer, LR scheduling, and Adam checks."""

from __future__ import annotations

import contextlib
import math
import os
import pathlib
import tempfile
from collections.abc import Iterator, Sequence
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
    already_marked = getattr(tensor, "_dynamo_weak_dynamic_indices", None)
    for dim in dim_list:
        dim_idx = dim if dim >= 0 else ndim + dim
        if 0 <= dim_idx < ndim and (
            already_marked is None or dim_idx not in already_marked
        ):
            maybe_mark(tensor, dim_idx)


_CONV_BWD_LOWERING_PATCHED = False


@contextlib.contextmanager
def reset_inductor_conv_bwd_patch_state() -> Iterator[None]:
    """Temporarily clear the one-shot Inductor conv-backward patch latch."""
    global _CONV_BWD_LOWERING_PATCHED
    prev = _CONV_BWD_LOWERING_PATCHED
    _CONV_BWD_LOWERING_PATCHED = False
    try:
        yield
    finally:
        _CONV_BWD_LOWERING_PATCHED = prev


def _patch_inductor_dynamic_conv_backward(
    *,
    conv_mod: Any = None,
    lowering_mod: Any = None,
) -> bool:
    """Bypass PyTorch 2.14+ Inductor ``convolution_backward_lowering`` stride specialization.

    In PyTorch 2.14+, ``torch._inductor.kernel.conv.convolution_backward_lowering``
    calls ``V.graph.sizevars.guard_int_seq(layout_dx.stride)`` for all non-2D
    convs (and whenever ``layout_optimization`` is False) *before* checking
    ``disable_triton_conv_bwd``, even though NVIDIA CUDA and all 1D/3D convs
    unconditionally fall back to ``aten_convolution_backward_fallback``. That
    stride guard concretizes dynamic sequence length ``T`` to a static int on
    every ``Conv1d`` backward, causing a per-length Inductor recompile storm.
    Routing non-2D and NVIDIA CUDA calls straight to
    ``aten_convolution_backward_fallback`` keeps identical cuDNN ATen backward
    kernels with zero static ``T`` specialization.
    """
    global _CONV_BWD_LOWERING_PATCHED
    if _CONV_BWD_LOWERING_PATCHED:
        return True
    if conv_mod is None or lowering_mod is None:
        try:
            import importlib  # noqa: PLC0415

            if conv_mod is None:
                conv_mod = importlib.import_module("torch._inductor.kernel.conv")
            if lowering_mod is None:
                lowering_mod = importlib.import_module("torch._inductor.lowering")
        except Exception:  # noqa: BLE001
            return False
    ind_lowering = lowering_mod

    orig_lowering = getattr(conv_mod, "convolution_backward_lowering", None)
    fallback_fn = getattr(conv_mod, "aten_convolution_backward_fallback", None)
    conv_ir = getattr(conv_mod, "ir", None)
    conv_bwd_op = getattr(
        getattr(getattr(torch, "ops", None), "aten", None),
        "convolution_backward",
        None,
    )
    conv_bwd_default = getattr(conv_bwd_op, "default", None)
    if not (
        callable(orig_lowering)
        and callable(fallback_fn)
        and conv_ir is not None
        and conv_bwd_default is not None
    ):
        return False

    def _dynamic_conv_bwd_lowering(
        grad_out: Any,
        input_tensor: Any,
        weight: Any,
        bias_sizes: Any,
        stride: Any,
        padding: Any,
        dilation: Any,
        transposed: bool,
        output_padding: Any,
        groups: int,
        output_mask: Any,
    ) -> Any:
        device_type = conv_ir.get_device_type(input_tensor)
        ndim = len(weight.get_size()) - 2
        if ndim != 2 or (device_type == "cuda" and not torch.version.hip):
            return fallback_fn(
                grad_out,
                input_tensor,
                weight,
                bias_sizes,
                stride,
                padding,
                dilation,
                transposed,
                output_padding,
                groups,
                output_mask,
            )
        return orig_lowering(
            grad_out,
            input_tensor,
            weight,
            bias_sizes,
            stride,
            padding,
            dilation,
            transposed,
            output_padding,
            groups,
            output_mask,
        )

    ind_lowering.register_lowering(conv_bwd_default, type_promotion_kind=None)(
        _dynamic_conv_bwd_lowering
    )
    _CONV_BWD_LOWERING_PATCHED = True
    return True


def configure_inductor_for_host(*, inductor_config: Any = None) -> int | None:
    """Enable Inductor graph caches and cap compile threads on low-RAM hosts."""
    configure_inductor_cache_env()
    if inductor_config is None:
        _patch_inductor_dynamic_conv_backward()
    try:
        if inductor_config is None:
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
    "reset_inductor_conv_bwd_patch_state",
    "supports_fused_adam",
    "to_cpu_state",
]
