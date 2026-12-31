"""Compile-time DeltaNet FLA prewarming and TorchInductor ``cpp_wrapper`` guards."""

from __future__ import annotations

import os
import pathlib
import shlex
import shutil
import sys
from typing import Any

import torch
from torch import nn

from stepcovnet import runtime
from stepcovnet.nn import deltanet


def prewarm_deltanet_fla_for_compile(
    model: nn.Module,
    device: torch.device,
    *,
    amp_dtype: torch.dtype | None = None,
    auto_resolve_amp: bool = False,
) -> int:
    """Register ``fla`` custom ops eagerly before ``torch.compile`` traces DeltaNet.

    Avoids Dynamo tracing into ``importlib.import_module("fla.ops...")`` and
    ``fla.backends.dispatch`` (which otherwise hits ``recompile_limit=8`` and
    stalls Inductor compilation on CUDA). When ``amp_dtype`` is ``None`` and
    ``auto_resolve_amp`` is ``False``, treats precision as explicit ``fp32`` and
    skips the ``fp16``/``bf16`` Triton canary probe.

    Args:
        model: Selection model being compiled.
        device: Target accelerator device.
        amp_dtype: Explicit autocast dtype, or ``None`` for ``fp32``/auto.
        auto_resolve_amp: When True and ``amp_dtype`` is ``None``, resolve the
            default autocast dtype for ``device``.

    Returns:
        Count of distinct DeltaNet head dimensions warmed for FLA custom ops.
    """
    if device.type != "cuda":
        return 0
    delta_mods = [
        mod for mod in model.modules() if isinstance(mod, deltanet.ChunkedGatedDeltaNet)
    ]
    if not delta_mods:
        return 0
    eff_dtype = (
        runtime.resolve_amp_dtype("auto", device)
        if amp_dtype is None and auto_resolve_amp
        else amp_dtype
    )
    warmed_dims: set[int] = set()
    if eff_dtype in (torch.float16, torch.bfloat16):
        for head_dim in sorted({int(mod.head_dim) for mod in delta_mods}):
            try:
                ok = deltanet.can_compile_bidelta_block_with_fla(
                    device,
                    head_dim,
                    amp_dtype=eff_dtype,
                    auto_resolve_amp=False,
                )
            except Exception as exc:
                print(
                    f"[WARN] DeltaNet FLA prewarm failed (head_dim={head_dim}, "
                    f"amp={eff_dtype}); falling back cleanly ({exc})",
                    flush=True,
                )
                deltanet._FLA_RUNTIME_DISABLED = True
                warmed_dims.clear()
                break
            if deltanet._FLA_RUNTIME_DISABLED:
                warmed_dims.clear()
                break
            if ok:
                warmed_dims.add(head_dim)
    for mod in delta_mods:
        mod._disable_compiled_wy_fallback = int(mod.head_dim) not in warmed_dims
    return len(warmed_dims)


def _has_usable_cxx_compiler() -> bool:
    """Return True when the configured ``CXX`` (or default ``g++``) is executable."""
    cxx = os.environ.get("CXX", "").strip()
    if cxx:
        try:
            tokens = shlex.split(cxx)
        except ValueError:
            return False
        exe = tokens[0]
        exe_path = pathlib.Path(exe)
        return (exe_path.is_file() and os.access(exe_path, os.X_OK)) or shutil.which(
            exe
        ) is not None
    return shutil.which("g++") is not None


def configure_cuda_cpp_wrapper_for_compile(
    device: torch.device,
    *,
    compile_mode: str | None = None,
    inductor_config: Any = None,
) -> tuple[bool, bool | None]:
    """Configure TorchInductor ``cpp_wrapper`` for Linux CUDA compiles.

    Static-shape Stage-2 compiled graphs without CUDAGraph capture (``default``,
    ``None``, ``max-autotune-no-cudagraphs``) dispatch thousands of Triton/CUDA
    kernels per step from Python, starving fast GPUs (e.g. A100 at 47% util)
    and contending with the prefetch thread on the GIL. Enabling Inductor's
    native C++ wrapper compiles the launch loop into a cached ``.so`` that
    releases the GIL (measured A100 speedup: 166.7ms -> 105.6ms/step, GPU util
    47% -> 81%, zero CUDAGraph VRAM leak).

    When CUDAGraph modes (``reduce-overhead`` / ``max-autotune``) or explicit
    ``TORCHINDUCTOR_CPP_WRAPPER=0`` opt-out are active, resets ``cpp_wrapper``
    to ``False`` so a prior compile in the same process never leaks sticky
    state. Returns ``(enabled, prev_value)`` so callers can restore ``prev_value``
    in a ``finally`` block.

    Args:
        device: Target accelerator device.
        compile_mode: Requested ``torch.compile`` mode string.
        inductor_config: Optional injected ``torch._inductor.config`` module.
    """
    if device.type != "cuda" or sys.platform != "linux":
        return False, None
    env_flag = os.environ.get("TORCHINDUCTOR_CPP_WRAPPER", "").strip().lower()
    env_disabled = env_flag in ("0", "false", "no", "off")
    norm_mode = compile_mode.strip().lower() if isinstance(compile_mode, str) else ""
    is_cudagraph_mode = norm_mode in ("reduce-overhead", "max-autotune")
    want_enable = (
        (not env_disabled) and (not is_cudagraph_mode) and _has_usable_cxx_compiler()
    )
    try:
        cfg_mod = inductor_config
        if cfg_mod is None:
            import torch._inductor.config as cfg_mod  # noqa: PLC0415

        if not hasattr(cfg_mod, "cpp_wrapper"):
            return False, None
        prev_val = bool(cfg_mod.cpp_wrapper)
        if not want_enable and not prev_val:
            return False, None
        cfg_mod.cpp_wrapper = bool(want_enable)
        return bool(want_enable), prev_val
    except Exception:  # noqa: BLE001
        return False, None


def restore_inductor_cpp_wrapper(
    prev_value: bool | None,
    *,
    inductor_config: Any = None,
) -> None:
    """Restore TorchInductor ``cpp_wrapper`` to ``prev_value`` when set.

    Args:
        prev_value: Prior ``cpp_wrapper`` boolean value, or ``None`` if unset.
        inductor_config: Optional injected ``torch._inductor.config`` module.
    """
    if prev_value is None:
        return
    try:
        cfg_mod = inductor_config
        if cfg_mod is None:
            import torch._inductor.config as cfg_mod  # noqa: PLC0415

        if hasattr(cfg_mod, "cpp_wrapper"):
            cfg_mod.cpp_wrapper = bool(prev_value)
    except Exception:  # noqa: BLE001
        return


__all__ = [
    "configure_cuda_cpp_wrapper_for_compile",
    "prewarm_deltanet_fla_for_compile",
    "restore_inductor_cpp_wrapper",
]
