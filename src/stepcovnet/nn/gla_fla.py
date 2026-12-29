"""Optional CUDA ``fla-core`` ``chunk_gla`` dispatch and fallback helpers."""

from __future__ import annotations

import importlib
import os
from collections.abc import Callable
from typing import Any, cast

import torch

__all__ = [
    "MIN_FLA_SHARED_MEM_BYTES_DEFAULT",
    "MIN_FLA_SHARED_MEM_BYTES_DH32_FP16",
    "as_fla_tensor",
    "blhd_to_bhld_fallback",
    "cuda_shared_memory_per_block",
    "dispatch_gla_scan",
    "fla_gla_eligible",
    "get_fla_gla",
    "is_fla_fallback_error",
    "is_runtime_disabled",
    "min_fla_shared_mem_bytes",
    "set_runtime_disabled",
    "try_run_fla_gla_scan",
]

# fla-core 0.6.1 chunk_gla uses BK/BV=[16,32] below 80 KiB shared memory
# (e.g. SM 7.5 64 KiB opt-in); bf16 stays gated at >= 80 KiB (no native SM 7.5 BF16 TC).
MIN_FLA_SHARED_MEM_BYTES_DH32_FP16 = 64 * 1024
MIN_FLA_SHARED_MEM_BYTES_DEFAULT = 80 * 1024

_FLA_UNRESOLVED: Any = object()
_fla_gla: Any = _FLA_UNRESOLVED
_CUDA_SHARED_MEM_CACHE: dict[int, int] = {}
_FLA_RUNTIME_DISABLED = False


def is_runtime_disabled() -> bool:
    """Return whether ``fla-core`` GLA fallback was disabled after a runtime error."""
    return _FLA_RUNTIME_DISABLED


def set_runtime_disabled(disabled: bool) -> None:
    """Enable or disable ``fla-core`` GLA dispatch for the current process.

    Args:
        disabled: When ``True``, bypass ``fla-core`` and use the pure-PyTorch scan.
    """
    global _FLA_RUNTIME_DISABLED
    _FLA_RUNTIME_DISABLED = bool(disabled)


@torch.compiler.disable()
def _import_fla_gla() -> Any:
    """Import ``fla.ops.gla`` outside Dynamo traces on cache miss.

    Returns:
        Imported ``fla.ops.gla`` module, or ``None`` when unavailable.
    """
    try:
        return importlib.import_module("fla.ops.gla")
    except ImportError:
        return None


def get_fla_gla() -> Any:
    """Return lazily imported ``fla.ops.gla`` module, or ``None`` when unavailable."""
    global _fla_gla
    if _fla_gla is _FLA_UNRESOLVED:
        _fla_gla = _import_fla_gla()
    return _fla_gla


def min_fla_shared_mem_bytes(
    head_dim: int,
    tc_dtype: torch.dtype = torch.bfloat16,
) -> int:
    """Return minimum CUDA opt-in shared memory (bytes) for ``fla-core`` GLA.

    Args:
        head_dim: Per-head channel width.
        tc_dtype: Tensor-core dispatch dtype (``float16`` or ``bfloat16``).

    Returns:
        Minimum required shared memory per block in bytes.
    """
    if head_dim <= 32 and tc_dtype == torch.float16:
        return MIN_FLA_SHARED_MEM_BYTES_DH32_FP16
    return MIN_FLA_SHARED_MEM_BYTES_DEFAULT


@torch.compiler.disable()
def _probe_cuda_shared_memory(idx: int) -> int:
    """Query CUDA opt-in shared memory per block outside Dynamo traces.

    Args:
        idx: CUDA device index.

    Returns:
        Max opt-in shared memory per block in bytes, or ``0`` on probe failure.
    """
    try:
        props = torch.cuda.get_device_properties(idx)
        return int(
            getattr(
                props,
                "shared_memory_per_block_optin",
                getattr(props, "shared_memory_per_block", 0),
            )
        )
    except (AssertionError, RuntimeError):
        return 0


def cuda_shared_memory_per_block(device: torch.device) -> int:
    """Return cached max opt-in shared memory per block (bytes) for a CUDA device.

    Args:
        device: Target CUDA device.

    Returns:
        Max opt-in shared memory per block in bytes, or ``0`` on probe failure.
    """
    idx = 0 if device.index is None else int(device.index)
    cached = _CUDA_SHARED_MEM_CACHE.get(idx)
    if cached is not None:
        return cached
    limit = _probe_cuda_shared_memory(idx)
    _CUDA_SHARED_MEM_CACHE[idx] = limit
    return limit


def is_fla_fallback_error(exc: BaseException) -> bool:
    """Return whether ``exc`` is a runtime or Triton error safe to fall back.

    Args:
        exc: Exception raised during ``fla-core`` execution.

    Returns:
        ``True`` for ``RuntimeError`` and Triton compilation/resource errors.
    """
    if isinstance(exc, RuntimeError):
        return True
    return any(
        cls.__module__.startswith("triton.")
        and cls.__name__ in ("TritonError", "OutOfResources", "CompilationError")
        for cls in type(exc).__mro__
    )


def as_fla_tensor(tensor: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
    """Cast and make contiguous only when needed for ``fla-core`` kernels.

    Args:
        tensor: Input tensor in BLHD layout.
        dtype: Target kernel dtype.

    Returns:
        Contiguous tensor of dtype ``dtype``.
    """
    out = tensor if tensor.dtype == dtype else tensor.to(dtype)
    return out if out.is_contiguous() else out.contiguous()


def fla_gla_eligible(
    device: torch.device,
    seq_len: int,
    head_dim: int,
    dev_type: str,
    tc_dtype: torch.dtype,
) -> bool:
    """Return whether tensor metadata and CUDA environment satisfy ``fla-core`` GLA.

    Args:
        device: Tensor device.
        seq_len: Sequence length ``L``.
        head_dim: Per-head channel width ``D_h``.
        dev_type: Normalized device type string.
        tc_dtype: Effective tensor-core compute dtype.

    Returns:
        ``True`` when ``fla.ops.gla.chunk_gla`` can be dispatched safely.
    """
    if (
        _FLA_RUNTIME_DISABLED
        or dev_type != "cuda"
        or tc_dtype not in (torch.float16, torch.bfloat16)
        or seq_len <= 1
        or head_dim < 16
        # Guard against Triton 16-bit odd head_dim miscompiles (matches DeltaNet).
        or (head_dim % 2) != 0
        or os.environ.get("STEPCOVNET_DISABLE_FLA_GLA", "").strip() == "1"
    ):
        return False
    if cuda_shared_memory_per_block(device) < min_fla_shared_mem_bytes(
        head_dim, tc_dtype=tc_dtype
    ):
        return False
    return get_fla_gla() is not None


@torch.compiler.disable()
def try_run_fla_gla_scan(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    log_a: torch.Tensor,
    *,
    head_dim: int,
) -> torch.Tensor | None:
    """Run ``fla.ops.gla.chunk_gla`` on BLHD tensors with safe fallback disable.

    Decorated with ``@torch.compiler.disable`` so Dynamo places a resumable
    graph break outside the ``try/except`` Triton fallback boundary.

    Args:
        q: Unscaled query tensor ``(B, L, H, D_h)``.
        k: Key tensor ``(B, L, H, D_h)``.
        v: Value tensor ``(B, L, H, D_h)``.
        log_a: Non-positive natural log-decay tensor ``(B, L, H, D_h)``.
        head_dim: Per-head width used for ``scale = head_dim ** -0.5``.

    Returns:
        Output tensor ``(B, L, H, D_h)``, or ``None`` if a Triton/runtime error
        triggered fallback (disabling ``fla-core`` GLA for this process).
    """
    global _FLA_RUNTIME_DISABLED
    fla_mod: Any = get_fla_gla()
    assert fla_mod is not None
    try:
        o_t, _ = fla_mod.chunk_gla(
            as_fla_tensor(q, q.dtype),
            as_fla_tensor(k, k.dtype),
            as_fla_tensor(v, v.dtype),
            as_fla_tensor(log_a, torch.float32),
            scale=float(head_dim) ** -0.5,
        )
    except Exception as exc:
        if not is_fla_fallback_error(exc):
            raise
        _FLA_RUNTIME_DISABLED = True
        return None
    return cast(torch.Tensor, o_t)


def blhd_to_bhld_fallback(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    log_a: torch.Tensor,
    *,
    head_dim: int,
    compute_dtype: torch.dtype,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Convert unscaled BLHD projections into prescaled BHLD fallback inputs.

    Args:
        q: Unscaled query tensor ``(B, L, H, D_h)``.
        k: Key tensor ``(B, L, H, D_h)``.
        v: Value tensor ``(B, L, H, D_h)``.
        log_a: Log-decay tensor ``(B, L, H, D_h)``.
        head_dim: Per-head width ``D_h``.
        compute_dtype: Target fallback scan compute dtype.

    Returns:
        Tuple ``(q, k, v, log_a)`` in ``(B, H, L, D_h)`` layout.
    """
    scale = float(head_dim) ** -0.5
    q_s = (
        (q.to(compute_dtype) * scale)
        if compute_dtype == torch.bfloat16
        else (q.float() * scale)
    )
    return (
        q_s.transpose(1, 2),
        k.to(compute_dtype).transpose(1, 2),
        v.to(compute_dtype).transpose(1, 2),
        log_a.transpose(1, 2),
    )


def dispatch_gla_scan(
    prep_blhd: Callable[
        [], tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]
    ],
    prep_bhld: Callable[
        [], tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]
    ],
    *,
    device: torch.device,
    seq_len: int,
    head_dim: int,
    dev_type: str,
    is_fp16: bool,
    compute_dtype: torch.dtype,
) -> tuple[
    torch.Tensor | None,
    tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor] | None,
]:
    """Dispatch eligible CUDA calls to ``fla-core`` BLHD scan or return BHLD inputs.

    Args:
        prep_blhd: Callback returning unscaled ``(q, k, v, log_a)`` in BLHD layout.
        prep_bhld: Callback returning prescaled ``(q, k, v, log_a)`` in BHLD layout.
        device: Input tensor device.
        seq_len: Sequence length ``L``.
        head_dim: Per-head width ``D_h``.
        dev_type: Normalized autocast device type string.
        is_fp16: True when running under fp16.
        compute_dtype: Preferred non-fp16 compute dtype.

    Returns:
        Tuple ``(fla_out_blhd, None)`` on fast-path success, else
        ``(None, (q_bhld, k_bhld, v_bhld, log_a_bhld))`` for the fallback scan.
    """
    if fla_gla_eligible(
        device, seq_len, head_dim, dev_type, torch.float16 if is_fp16 else compute_dtype
    ):
        q, k, v, log_a = prep_blhd()
        o_fla = try_run_fla_gla_scan(q, k, v, log_a, head_dim=head_dim)
        if o_fla is not None:
            return o_fla, None
        return None, blhd_to_bhld_fallback(
            q, k, v, log_a, head_dim=head_dim, compute_dtype=compute_dtype
        )
    return None, prep_bhld()
