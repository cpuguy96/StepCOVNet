"""Chunked parallel WY Gated DeltaNet with zero-grounding guarantees.

Implements loop-free intra-chunk WY householder factorization via nilpotent
unitriangular solve ``(I + A)^{-1}`` and factored sequential inter-chunk state
scan over chunk-boundary recurrence operators.

Strict zero-grounding invariants (no learnable biases on Q/K/V/gate/out
projections and zero-bias :class:`ItgptRmsNorm` before ``out_proj``)
ensure exact ``0.00e+00`` outputs for ``x == 0`` even after training.
"""

from __future__ import annotations

import contextlib
import importlib
import inspect
import os
from typing import Any, cast

import torch
from torch import nn
from torch.nn import functional as nn_func

from stepcovnet import runtime
from stepcovnet.nn import norms as transformer

_FLA_UNRESOLVED: Any = object()
_fla_gated_delta_rule: Any = _FLA_UNRESOLVED
_fla_chunk_mod: Any = _FLA_UNRESOLVED
_fla_custom_op_fn: Any = _FLA_UNRESOLVED
_FLA_CHUNK_SIZE = 64
_FLA_COMPILED_PROBE_CACHE: dict[tuple[int, int, torch.dtype], bool] = {}
_FLA_FWD_REQUIRED_PARAMS = frozenset(
    (
        "q",
        "k",
        "v",
        "g",
        "beta",
        "scale",
        "initial_state",
        "output_final_state",
        "chunk_size",
    )
)
_FLA_BWD_REQUIRED_PARAMS = frozenset(
    (
        "q",
        "k",
        "v",
        "g",
        "beta",
        "A",
        "scale",
        "initial_state",
        "do",
        "dht",
        "chunk_size",
    )
)


def _get_fla_gated_delta_rule() -> Any:
    """Import ``fla.ops.gated_delta_rule`` lazily on first eligible CUDA call."""
    global _fla_gated_delta_rule
    if _fla_gated_delta_rule is _FLA_UNRESOLVED:
        try:
            _fla_gated_delta_rule = importlib.import_module("fla.ops.gated_delta_rule")
        except ImportError:
            _fla_gated_delta_rule = None
    return _fla_gated_delta_rule


def _has_required_params(fn: Any, required: frozenset[str]) -> bool:
    """Return True when ``fn`` accepts all keyword parameter names in ``required``."""
    try:
        params = inspect.signature(fn).parameters
    except (TypeError, ValueError):
        return False
    return required.issubset(params.keys())


def _get_fla_chunk_mod() -> Any:
    """Import ``fla.ops.gated_delta_rule.chunk`` lazily after signature validation."""
    global _fla_chunk_mod
    if _fla_chunk_mod is _FLA_UNRESOLVED:
        try:
            mod = importlib.import_module("fla.ops.gated_delta_rule.chunk")
            fwd_fn = getattr(mod, "chunk_gated_delta_rule_fwd", None)
            bwd_fn = getattr(mod, "chunk_gated_delta_rule_bwd", None)
            if (
                callable(fwd_fn)
                and callable(bwd_fn)
                and _has_required_params(fwd_fn, _FLA_FWD_REQUIRED_PARAMS)
                and _has_required_params(bwd_fn, _FLA_BWD_REQUIRED_PARAMS)
            ):
                _fla_chunk_mod = mod
            else:
                _fla_chunk_mod = None
        except ImportError:
            _fla_chunk_mod = None
    return _fla_chunk_mod


def _get_fla_custom_op() -> Any:
    """Return a Dynamo-traceable ``torch.library.custom_op`` for ``fla-core``.

    Wrapping ``chunk_gated_delta_rule_fwd`` and ``chunk_gated_delta_rule_bwd``
    as opaque custom ops lets ``torch.compile`` fuse an entire
    ``AdaLNZeroBiDeltaBlock`` (norm + QKV prep + bidirectional scan + RMSNorm +
    output gate + Conformer conv + FFN) into one CUDA graph-free Inductor
    region instead of 6 fragmented subgraphs separated by eager Triton calls.
    """
    global _fla_custom_op_fn
    if _fla_custom_op_fn is not _FLA_UNRESOLVED:
        return _fla_custom_op_fn
    if _get_fla_chunk_mod() is None or not hasattr(
        getattr(torch, "library", None), "custom_op"
    ):
        _fla_custom_op_fn = None
        return None
    existing_ns = getattr(torch.ops, "stepcovnet", None)
    if existing_ns is not None and hasattr(existing_ns, "fla_gated_delta_rule_fwd"):
        _fla_custom_op_fn = existing_ns.fla_gated_delta_rule_fwd
        return _fla_custom_op_fn

    @torch.library.custom_op(
        "stepcovnet::fla_gated_delta_rule_fwd",
        mutates_args=(),
    )
    def _fla_gdr_fwd(
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        g: torch.Tensor,
        beta: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        chunk_mod = _get_fla_chunk_mod()
        assert chunk_mod is not None
        dev_ctx = torch.cuda.device(q.device) if q.is_cuda else contextlib.nullcontext()
        with dev_ctx:
            g_out, o, mat_a, *_ = chunk_mod.chunk_gated_delta_rule_fwd(
                q=q.contiguous(),
                k=k.contiguous(),
                v=v.contiguous(),
                g=g.contiguous(),
                beta=beta.contiguous(),
                scale=1.0,
                initial_state=None,
                output_final_state=False,
                chunk_size=_FLA_CHUNK_SIZE,
            )
        return o, mat_a.to(q.dtype), g_out

    @_fla_gdr_fwd.register_fake
    def _fla_gdr_fwd_fake(
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        g: torch.Tensor,
        beta: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        del k, beta
        return (
            torch.empty_like(v),
            q.new_empty(q.shape[0], q.shape[1], q.shape[2], _FLA_CHUNK_SIZE),
            torch.empty_like(g, dtype=torch.float32),
        )

    @torch.library.custom_op(
        "stepcovnet::fla_gated_delta_rule_bwd",
        mutates_args=(),
    )
    def _fla_gdr_bwd(
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        g_out: torch.Tensor,
        beta: torch.Tensor,
        mat_a: torch.Tensor,
        grad_o: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        chunk_mod = _get_fla_chunk_mod()
        assert chunk_mod is not None
        dev_ctx = torch.cuda.device(q.device) if q.is_cuda else contextlib.nullcontext()
        with dev_ctx:
            dq, dk, dv, db, dg, *_ = chunk_mod.chunk_gated_delta_rule_bwd(
                q=q.contiguous(),
                k=k.contiguous(),
                v=v.contiguous(),
                g=g_out.contiguous(),
                beta=beta.contiguous(),
                A=mat_a.contiguous(),
                scale=1.0,
                initial_state=None,
                do=grad_o.contiguous(),
                dht=None,
                chunk_size=_FLA_CHUNK_SIZE,
            )
        return dq, dk, dv, dg, db

    @_fla_gdr_bwd.register_fake
    def _fla_gdr_bwd_fake(
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        g_out: torch.Tensor,
        beta: torch.Tensor,
        mat_a: torch.Tensor,
        grad_o: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        del mat_a, grad_o
        return (
            torch.empty_like(q),
            torch.empty_like(k),
            torch.empty_like(v),
            torch.empty_like(g_out),
            torch.empty_like(beta),
        )

    def _setup_context(
        ctx: Any,
        inputs: tuple[torch.Tensor, ...],
        output: tuple[torch.Tensor, ...],
    ) -> None:
        q, k, v, _g, beta = inputs
        _o, mat_a, g_out = output
        ctx.set_materialize_grads(False)
        ctx.save_for_backward(q, k, v, g_out, beta, mat_a)

    def _backward(
        ctx: Any,
        grad_o: torch.Tensor | None,
        _grad_a: torch.Tensor | None,
        _grad_g: torch.Tensor | None,
    ) -> tuple[torch.Tensor | None, ...]:
        if grad_o is None:
            return (None, None, None, None, None)
        q, k, v, g_out, beta, mat_a = ctx.saved_tensors
        return _fla_gdr_bwd(q, k, v, g_out, beta, mat_a, grad_o)

    _fla_gdr_fwd.register_autograd(_backward, setup_context=_setup_context)
    _fla_custom_op_fn = _fla_gdr_fwd
    return _fla_custom_op_fn


# fla-core chunk_gated_delta_rule_bwd_wy_dqkg requires 72 KiB shared memory at
# Dh=64 (gated at >= 80 KiB). At Dh <= 32 with fp16, fla 0.6.1 fits within
# SM 7.5 64 KiB opt-in shared memory (verified fwd+bwd on RTX 2080 fp16:
# 3.87e-4 max abs parity, 1.19x eager speedup vs WY); bf16 stays at >= 80 KiB
# because SM 7.5 lacks native BF16 tensor cores and was not probed in bf16.
_MIN_FLA_SHARED_MEM_BYTES_DH32_FP16 = 64 * 1024
_MIN_FLA_SHARED_MEM_BYTES_DEFAULT = 80 * 1024
_CUDA_SHARED_MEM_CACHE: dict[int, int] = {}
_FLA_RUNTIME_DISABLED = False


def _min_fla_shared_mem_bytes(
    head_dim: int,
    tc_dtype: torch.dtype = torch.bfloat16,
) -> int:
    """Return minimum CUDA opt-in shared memory (bytes) for ``fla-core`` dispatch.

    Args:
        head_dim: Max per-head channel width across Q/K and V.
        tc_dtype: Tensor-core dispatch dtype (``float16`` or ``bfloat16``).
    """
    if head_dim <= 32 and tc_dtype == torch.float16:
        return _MIN_FLA_SHARED_MEM_BYTES_DH32_FP16
    return _MIN_FLA_SHARED_MEM_BYTES_DEFAULT


def _cuda_shared_memory_per_block(device: torch.device) -> int:
    """Return cached max opt-in shared memory per block (bytes) for a CUDA device."""
    idx = 0 if device.index is None else int(device.index)
    cached = _CUDA_SHARED_MEM_CACHE.get(idx)
    if cached is not None:
        return cached
    try:
        props = torch.cuda.get_device_properties(idx)
        limit = int(
            getattr(
                props,
                "shared_memory_per_block_optin",
                getattr(props, "shared_memory_per_block", 0),
            )
        )
    except (AssertionError, RuntimeError):
        limit = 0
    _CUDA_SHARED_MEM_CACHE[idx] = limit
    return limit


def _is_fla_fallback_error(exc: BaseException) -> bool:
    """Return whether ``exc`` is a runtime or Triton error safe to fall back.

    Triton ``OutOfResources`` and ``CompilationError`` inherit from
    ``triton.errors.TritonError(Exception)`` rather than ``RuntimeError``, so
    inspect the MRO without importing ``triton`` eagerly on CPU/TPU hosts.

    Args:
        exc: Exception raised during ``fla-core`` execution.
    """
    if isinstance(exc, RuntimeError):
        return True
    return any(
        cls.__module__.startswith("triton.")
        and cls.__name__ in ("TritonError", "OutOfResources", "CompilationError")
        for cls in type(exc).__mro__
    )


def _fla_deltanet_eligible(
    device: torch.device,
    seq_len: int,
    k_dim: int,
    v_dim: int,
    dev_type: str,
    tc_dtype: torch.dtype,
) -> bool:
    """Return whether tensor metadata and CUDA environment satisfy ``fla-core``."""
    head_dim = max(k_dim, v_dim)
    if (
        _FLA_RUNTIME_DISABLED
        or dev_type != "cuda"
        or tc_dtype not in (torch.float16, torch.bfloat16)
        or seq_len <= 1
        or min(k_dim, v_dim) < 16
        # fla-core 0.6.1 chunk_o.py documents Triton IMA miscompile on 16-bit odd K/V.
        or (k_dim % 2) != 0
        or (v_dim % 2) != 0
        or os.environ.get("STEPCOVNET_DISABLE_FLA_DELTANET", "").strip() == "1"
    ):
        return False
    if _cuda_shared_memory_per_block(device) < _min_fla_shared_mem_bytes(
        head_dim, tc_dtype=tc_dtype
    ):
        return False
    return _get_fla_gated_delta_rule() is not None


def _supports_fla_deltanet(
    q: torch.Tensor,
    v: torch.Tensor,
    *,
    blhd: bool = False,
) -> tuple[bool, torch.dtype]:
    """Return ``(enabled, tc_dtype)`` for optional CUDA ``fla-core`` dispatch."""
    dev_type, tc_dtype = _resolve_tc_dtype(q, v)
    seq_dim = 1 if blhd else 2
    ok = _fla_deltanet_eligible(
        q.device,
        int(q.shape[seq_dim]),
        int(q.shape[-1]),
        int(v.shape[-1]),
        dev_type,
        tc_dtype,
    )
    return ok, tc_dtype


def _can_use_fla_for_input(
    x: torch.Tensor,
    head_dim: int,
) -> tuple[bool, torch.dtype]:
    """Return ``(enabled, tc_dtype)`` when input ``(B, L, D)`` can use ``fla-core``."""
    dev_type, tc_dtype = _resolve_tc_dtype(x, x)
    ok = _fla_deltanet_eligible(
        x.device,
        int(x.shape[1]),
        head_dim,
        head_dim,
        dev_type,
        tc_dtype,
    )
    return ok, tc_dtype


def _probe_fla_custom_op_once(
    device: torch.device,
    head_dim: int,
    tc_dtype: torch.dtype,
    custom_op: Any,
) -> bool:
    """Eagerly canary-probe ``fla`` fwd+bwd once before enabling whole-block compile.

    Because Dynamo does not route custom-op runtime errors into Python
    ``try/except`` fallbacks inside a compiled graph, this one-shot eager probe
    verifies Triton shared-memory/compilation feasibility before opting into
    whole-block ``AdaLNZeroBiDeltaBlock.compile(dynamic=None)``.
    """
    global _FLA_RUNTIME_DISABLED
    dev_idx = 0 if device.index is None else int(device.index)
    cache_key = (dev_idx, int(head_dim), tc_dtype)
    cached = _FLA_COMPILED_PROBE_CACHE.get(cache_key)
    if cached is not None:
        return cached
    if not torch.cuda.is_available():
        return True
    try:
        with torch.enable_grad():
            q = torch.zeros(
                (1, _FLA_CHUNK_SIZE, 1, int(head_dim)),
                device=device,
                dtype=tc_dtype,
                requires_grad=True,
            )
            k = torch.zeros_like(q, requires_grad=True)
            v = torch.zeros_like(q, requires_grad=True)
            g = torch.zeros(
                (1, _FLA_CHUNK_SIZE, 1),
                device=device,
                dtype=torch.float32,
                requires_grad=True,
            )
            beta = torch.zeros_like(g, requires_grad=True)
            o, _, _ = custom_op(q, k, v, g, beta)
            torch.autograd.grad(o.sum(), (q, k, v, g, beta))
        _FLA_COMPILED_PROBE_CACHE[cache_key] = True
        return True
    except Exception as exc:
        if not _is_fla_fallback_error(exc):
            raise
        _FLA_RUNTIME_DISABLED = True
        _FLA_COMPILED_PROBE_CACHE[cache_key] = False
        return False


def can_compile_bidelta_block_with_fla(
    device: torch.device,
    head_dim: int,
    *,
    amp_dtype: torch.dtype | None = None,
    auto_resolve_amp: bool = True,
) -> bool:
    """Return True when whole ``AdaLNZeroBiDeltaBlock`` compile can use ``fla``.

    Warms the shared-memory cache, lazy ``fla`` custom-op registration, and
    one-shot eager Triton canary probe ahead of Dynamo tracing so whole-block
    ``blk.compile(dynamic=None)`` never crashes on Triton shared-memory limits
    or traces into the dynamic Kogge-Stone WY while-loop fallback.
    """
    if (
        _FLA_RUNTIME_DISABLED
        or device.type != "cuda"
        or os.environ.get("STEPCOVNET_DISABLE_FLA_DELTANET", "").strip() == "1"
    ):
        return False
    dh = int(head_dim)
    if dh < 16 or (dh % 2) != 0:
        return False
    eff_dtype = (
        runtime.resolve_amp_dtype("auto", device)
        if amp_dtype is None and auto_resolve_amp
        else amp_dtype
    )
    if eff_dtype not in (torch.float16, torch.bfloat16):
        return False
    if _cuda_shared_memory_per_block(device) < _min_fla_shared_mem_bytes(
        dh, tc_dtype=eff_dtype
    ):
        return False
    if _get_fla_gated_delta_rule() is None:
        return False
    custom_op = _get_fla_custom_op()
    if custom_op is None:
        return False
    return _probe_fla_custom_op_once(device, dh, eff_dtype, custom_op)


def _as_fla_tensor(tensor: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
    """Cast and make contiguous only when needed for ``fla-core`` kernels."""
    out = tensor if tensor.dtype == dtype else tensor.to(dtype)
    return out if out.is_contiguous() else out.contiguous()


def _run_fla_deltanet_scan(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    log_a: torch.Tensor,
    beta: torch.Tensor,
    tc_dtype: torch.dtype,
    *,
    blhd: bool = False,
) -> torch.Tensor:
    """Execute fused Triton ``fla-core`` chunked Gated DeltaNet scan on CUDA."""
    fla_mod: Any = _get_fla_gated_delta_rule()
    assert fla_mod is not None
    if blhd:
        q_t = _as_fla_tensor(q, tc_dtype)
        k_t = _as_fla_tensor(k, tc_dtype)
        v_t = _as_fla_tensor(v, tc_dtype)
        g_t = _as_fla_tensor(log_a, torch.float32)
        b_t = _as_fla_tensor(beta, torch.float32)
    else:
        q_t = q.to(tc_dtype).transpose(1, 2).contiguous()
        k_t = k.to(tc_dtype).transpose(1, 2).contiguous()
        v_t = v.to(tc_dtype).transpose(1, 2).contiguous()
        g_t = log_a.float().transpose(1, 2).contiguous()
        b_t = beta.float().transpose(1, 2).contiguous()
    custom_op = (
        _get_fla_custom_op()
        if getattr(fla_mod, "__name__", "") == "fla.ops.gated_delta_rule"
        else None
    )
    if custom_op is not None:
        o_t, _, _ = custom_op(q_t, k_t, v_t, g_t, b_t)
    else:
        o_t, _ = fla_mod.chunk_gated_delta_rule(
            q_t,
            k_t,
            v_t,
            g=g_t,
            beta=b_t,
            scale=1.0,
        )
    o_out = cast(torch.Tensor, o_t)
    return o_out if blhd else o_out.transpose(1, 2).contiguous().float()


def _resolve_device_type(x: torch.Tensor) -> str:
    """Return a PyTorch autocast-compatible device type string."""
    dev_type = x.device.type
    return dev_type if dev_type in ("cuda", "cpu", "tpu", "xla") else "cpu"


def _resolve_tc_dtype(q: torch.Tensor, v: torch.Tensor) -> tuple[str, torch.dtype]:
    """Return ``(device_type, tensor_core_dtype)`` for chunk matmuls."""
    dev_type = _resolve_device_type(q)
    if torch.is_autocast_enabled(dev_type):
        ac_dtype = torch.get_autocast_dtype(dev_type)
        if ac_dtype in (torch.bfloat16, torch.float16):
            return dev_type, ac_dtype
    if v.dtype in (torch.bfloat16, torch.float16):
        return dev_type, v.dtype
    if q.dtype in (torch.bfloat16, torch.float16):
        return dev_type, q.dtype
    return dev_type, torch.float32


def _block_unitriangular_inv(strict_tril_a: torch.Tensor) -> torch.Tensor:
    """Invert ``(I + A)`` for strictly lower-triangular ``A`` via block recursion.

    Uses ``[[L00^{-1}, 0], [-L11^{-1} L10 L00^{-1}, L11^{-1}]]`` over power-of-2
    padded chunks flattened to rank 3 (``(-1, N, N)``). Unlike the explicit
    doubling expansion ``(I - A)(I + A^2)...(I + A^{16})`` — whose ``A^{16}``
    entries exceed ``1e8`` and suffer catastrophic ``fp32`` cancellation at
    ``chunk_size >= 32`` when keys align — block recursion keeps all
    intermediates bounded near ``O(1)`` with ``~1e-7`` residual and 24x fewer
    FLOPs at ``C=32``.

    Args:
        strict_tril_a: Strictly lower-triangular matrix ``(..., C, C)`` in
            floating-point precision.

    Returns:
        Exact inverse ``(I + A)^{-1}`` with the same shape and dtype.
    """
    c = int(strict_tril_a.shape[-1])
    if c <= 1:
        eye1 = torch.eye(c, device=strict_tril_a.device, dtype=strict_tril_a.dtype)
        return eye1 - strict_tril_a
    n = 1 << (c - 1).bit_length()
    pad = n - c
    padded = nn_func.pad(strict_tril_a, (0, pad, 0, pad)) if pad > 0 else strict_tril_a
    lead_shape = padded.shape[:-2]
    flat = padded.reshape(-1, n, n)
    eye2 = torch.eye(2, device=flat.device, dtype=flat.dtype)

    def _invert_pow2(mat_a: torch.Tensor) -> torch.Tensor:
        sz = int(mat_a.shape[-1])
        if sz == 2:
            return eye2 - mat_a
        half = sz // 2
        a00 = mat_a[:, :half, :half]
        a11 = mat_a[:, half:, half:]
        l10 = mat_a[:, half:, :half]
        inv_both = _invert_pow2(torch.cat([a00, a11], dim=0))
        inv00, inv11 = inv_both.chunk(2, dim=0)
        inv10 = -torch.matmul(torch.matmul(inv11, l10), inv00)
        zeros_top = torch.zeros_like(inv10)
        top = torch.cat([inv00, zeros_top], dim=-1)
        bot = torch.cat([inv10, inv11], dim=-1)
        return torch.cat([top, bot], dim=-2)

    inv_flat = _invert_pow2(flat)
    return inv_flat.reshape(*lead_shape, n, n)[..., :c, :c]


def gated_deltanet_recurrent_ref(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    log_a: torch.Tensor,
    beta: torch.Tensor,
) -> torch.Tensor:
    """Compute exact step-by-step ``O(L)`` Gated DeltaNet recurrence.

    Evaluates ``S_t = exp(log_a_t) * S_{t-1}`` followed by
    ``S_t = S_t + beta_t * k_t (v_t^T - k_t^T S_t)`` and ``o_t = q_t^T S_t``
    in ``torch.float32`` precision as the numerical ground-truth reference.

    Args:
        q: Query tensor ``(B, H, L, D_h)``.
        k: Key tensor ``(B, H, L, D_h)``.
        v: Value tensor ``(B, H, L, D_h)``.
        log_a: Log-retention gates ``(B, H, L)`` with values in ``(-inf, 0]``.
        beta: Delta write rates ``(B, H, L)`` with values in ``(0, 1)``.

    Returns:
        Recurrent output tensor ``(B, H, L, D_h)`` in ``torch.float32``.
    """
    b, h, seq_len, d_h = q.shape
    dev_type = _resolve_device_type(q)
    if seq_len == 0:
        return q.float()
    with torch.amp.autocast(device_type=dev_type, enabled=False):
        qf = q.float()
        kf = k.float()
        vf = v.float()
        g = torch.exp(log_a.float())
        bf = beta.float()
        state = q.new_zeros((b, h, d_h, d_h), dtype=torch.float32)
        outs: list[torch.Tensor] = []
        for t in range(seq_len):
            s_decayed = state * g[:, :, t].unsqueeze(-1).unsqueeze(-1)
            k_t = kf[:, :, t, :]
            v_t = vf[:, :, t, :]
            beta_t = bf[:, :, t].unsqueeze(-1)
            pred_t = torch.matmul(k_t.unsqueeze(-2), s_decayed).squeeze(-2)
            delta_t = beta_t * (v_t - pred_t)
            state = s_decayed + torch.matmul(k_t.unsqueeze(-1), delta_t.unsqueeze(-2))
            o_t = torch.matmul(qf[:, :, t, :].unsqueeze(-2), state).squeeze(-2)
            outs.append(o_t)
        return torch.stack(outs, dim=2)


def _chunked_wy_deltanet_scan(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    log_a: torch.Tensor,
    beta: torch.Tensor,
    *,
    chunk_size: int,
    strict_tril_mask: torch.Tensor | None = None,
    causal_tril_mask: torch.Tensor | None = None,
    eye_c: torch.Tensor | None = None,
    eye_dh: torch.Tensor | None = None,
) -> torch.Tensor:
    """Run factored chunked WY Gated DeltaNet scan with fp32 state accumulation.

    Keeps cumulative log-decays, exponentials, triangular WY solves, and
    inter-chunk state accumulation in ``torch.float32`` while dispatching chunk
    matmuls in active autocast TensorCore precision (``bf16``/``fp16``).

    Args:
        q: Query tensor ``(B, H, L, D_h)``.
        k: Key tensor ``(B, H, L, D_h)``.
        v: Value tensor ``(B, H, L, D_h)``.
        log_a: Log-retention gates ``(B, H, L)``.
        beta: Delta write rates ``(B, H, L)``.
        chunk_size: Positive chunk length ``C``.
        strict_tril_mask: Optional boolean mask ``(1, 1, 1, C, C)`` with
            ``j < i`` true.
        causal_tril_mask: Optional boolean mask ``(1, 1, 1, C, C)`` with
            ``j <= i`` true.
        eye_c: Optional identity matrix ``(1, 1, 1, C, C)``.
        eye_dh: Optional identity matrix ``(1, 1, 1, D_h, D_h)`` used for the
            parallel Kogge-Stone inter-chunk operator scan.

    Returns:
        Output tensor ``(B, H, L, D_h)`` in ``torch.float32``.
    """
    b, h, seq_len, d_h = q.shape
    if seq_len == 0:
        return q.float()
    c = int(chunk_size)
    pad = (c - (seq_len % c)) % c
    dev_type, tc_dtype = _resolve_tc_dtype(q, v)

    with torch.amp.autocast(device_type=dev_type, enabled=False):
        qf = q.float()
        kf = k.float()
        vf = v.float()
        laf = log_a.float()
        bf = beta.float()

        if pad > 0:
            qf = nn_func.pad(qf, (0, 0, 0, pad))
            kf = nn_func.pad(kf, (0, 0, 0, pad))
            vf = nn_func.pad(vf, (0, 0, 0, pad))
            laf = nn_func.pad(laf, (0, pad))
            bf = nn_func.pad(bf, (0, pad))

        total_len = seq_len + pad
        num_chunks = total_len // c
        qc = qf.view(b, h, num_chunks, c, d_h)
        kc = kf.view(b, h, num_chunks, c, d_h)
        vc = vf.view(b, h, num_chunks, c, d_h)
        lac = laf.view(b, h, num_chunks, c)
        bc = bf.view(b, h, num_chunks, c)

        device = q.device
        strict_mask = (
            strict_tril_mask.to(device=device)
            if strict_tril_mask is not None
            else torch.tril(
                torch.ones((c, c), device=device, dtype=torch.bool),
                diagonal=-1,
            ).view(1, 1, 1, c, c)
        )
        causal_mask = (
            causal_tril_mask.to(device=device)
            if causal_tril_mask is not None
            else torch.tril(
                torch.ones((c, c), device=device, dtype=torch.bool),
                diagonal=0,
            ).view(1, 1, 1, c, c)
        )
        eye_c_t = (
            eye_c.to(device=device, dtype=torch.float32)
            if eye_c is not None
            else torch.eye(c, device=device, dtype=torch.float32).view(1, 1, 1, c, c)
        )

        g_cum = torch.cumsum(lac, dim=-1)
        g_diff = g_cum.unsqueeze(-1) - g_cum.unsqueeze(-2)
        g_causal = torch.exp(g_diff.clamp(min=-60.0, max=0.0))
        g_strict = torch.where(strict_mask, g_causal, 0.0)
        g_intra = torch.where(causal_mask, g_causal, 0.0)

        qc_tc = qc.to(tc_dtype)
        kc_tc = kc.to(tc_dtype)
        kk = torch.matmul(kc_tc, kc_tc.transpose(-1, -2)).float()
        mat_a = bc.unsqueeze(-1) * kk * g_strict

        exp_g = torch.exp(g_cum)
        k_scaled = kc * (bc * exp_g).unsqueeze(-1)
        v_scaled = vc * bc.unsqueeze(-1)
        if dev_type in ("tpu", "xla"):
            mat_t = _block_unitriangular_inv(mat_a)
            w_chunk = torch.matmul(mat_t, k_scaled)
            u_chunk = torch.matmul(mat_t, v_scaled)
        else:
            wu_chunk = torch.linalg.solve_triangular(
                eye_c_t + mat_a,
                torch.cat([k_scaled, v_scaled], dim=-1),
                upper=False,
                unitriangular=True,
            )
            w_chunk, u_chunk = wu_chunk.split(d_h, dim=-1)

        q_scaled = qc * exp_g.unsqueeze(-1)
        attn_intra = torch.matmul(qc_tc, kc_tc.transpose(-1, -2)).float() * g_intra

        if num_chunks == 1:
            o_chunk = torch.matmul(
                attn_intra.to(tc_dtype), u_chunk.to(tc_dtype)
            ).float()
            return o_chunk.reshape(b, h, total_len, d_h)[:, :, :seq_len, :]

        g_end = g_cum[..., -1:]
        exp_g_to_end = torch.exp((g_end - g_cum).clamp(min=-60.0, max=0.0))
        exp_g_end = exp_g[..., -1].unsqueeze(-1).unsqueeze(-1)
        k_decay_t = (kc * exp_g_to_end.unsqueeze(-1)).transpose(-1, -2)

        eye_dh_t = (
            eye_dh.to(device=device, dtype=torch.float32)
            if eye_dh is not None
            else torch.eye(d_h, device=device, dtype=torch.float32).view(
                1, 1, 1, d_h, d_h
            )
        )
        # Parallel O(log num_chunks) Kogge-Stone associative scan over chunk
        # boundary operators: S_c = M_c @ S_{c-1} + B_c where
        # M_c = exp(g_end_c) * I - K_decay_c^T @ W_c, B_c = K_decay_c^T @ U_c.
        # Only chunks 0..num_chunks-2 contribute to states entering 1..num_chunks-1.
        kd_prev = k_decay_t[:, :, :-1]
        wu_prev = torch.cat([w_chunk[:, :, :-1], u_chunk[:, :, :-1]], dim=-1)
        mb_prev = torch.matmul(kd_prev, wu_prev)
        kw_prev, b_acc = mb_prev.split(d_h, dim=-1)
        m_acc = exp_g_end[:, :, :-1] * eye_dh_t - kw_prev
        n_prev = num_chunks - 1
        offset = 1
        while offset < n_prev:
            m_l = m_acc[:, :, :-offset]
            b_l = b_acc[:, :, :-offset]
            m_r = m_acc[:, :, offset:]
            b_r = b_acc[:, :, offset:]
            mb_comb = torch.matmul(m_r, torch.cat([m_l, b_l], dim=-1))
            m_new, mb_new = mb_comb.split(d_h, dim=-1)
            m_acc = torch.cat([m_acc[:, :, :offset], m_new], dim=2)
            b_acc = torch.cat([b_acc[:, :, :offset], mb_new + b_r], dim=2)
            offset *= 2

        qw_tail = torch.cat([q_scaled[:, :, 1:], w_chunk[:, :, 1:]], dim=-2).to(
            tc_dtype
        )
        qw_s = torch.matmul(qw_tail, b_acc.to(tc_dtype)).float()
        o_inter_tail, w_s = qw_s.split(c, dim=-2)
        v_new = torch.cat([u_chunk[:, :, :1], u_chunk[:, :, 1:] - w_s], dim=2)
        o_inter = torch.cat([torch.zeros_like(u_chunk[:, :, :1]), o_inter_tail], dim=2)
        o_intra = torch.matmul(attn_intra.to(tc_dtype), v_new.to(tc_dtype)).float()
        o_chunk = o_inter + o_intra
        return o_chunk.reshape(b, h, total_len, d_h)[:, :, :seq_len, :]


@torch.compiler.disable
def _run_eager_wy_deltanet_scan(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    log_a: torch.Tensor,
    beta: torch.Tensor,
    *,
    chunk_size: int,
    strict_tril_mask: torch.Tensor,
    causal_tril_mask: torch.Tensor,
    eye_c: torch.Tensor,
    eye_dh: torch.Tensor,
) -> torch.Tensor:
    """Run ``_chunked_wy_deltanet_scan`` eagerly outside Dynamo when opted in."""
    return _chunked_wy_deltanet_scan(
        q,
        k,
        v,
        log_a,
        beta,
        chunk_size=chunk_size,
        strict_tril_mask=strict_tril_mask,
        causal_tril_mask=causal_tril_mask,
        eye_c=eye_c,
        eye_dh=eye_dh,
    )


class ChunkedGatedDeltaNet(nn.Module):
    """Chunked parallel WY Gated DeltaNet with zero-grounding invariants.

    All linear projections except retention log-gate ``a_proj`` and Delta rate
    ``b_proj`` omit bias, and post-recurrence normalization uses zero-bias
    :class:`ItgptRmsNorm` so zero inputs produce exact ``0.00e+00`` outputs.

    Args:
        d_model: Hidden feature width (divisible by ``n_heads``).
        n_heads: Number of DeltaNet state heads.
        chunk_size: Parallel chunk size for WY factorization.
        dropout: Output dropout probability.
    """

    def __init__(
        self,
        d_model: int = 256,
        n_heads: int = 8,
        chunk_size: int = 32,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        self.d_model = int(d_model)
        self.n_heads = int(n_heads)
        self.chunk_size = max(1, int(chunk_size))
        if self.d_model % self.n_heads != 0:
            raise ValueError(
                f"d_model={self.d_model} must be divisible by n_heads={self.n_heads}"
            )
        self.head_dim = self.d_model // self.n_heads

        self.q_proj = nn.Linear(self.d_model, self.d_model, bias=False)
        self.k_proj = nn.Linear(self.d_model, self.d_model, bias=False)
        self.v_proj = nn.Linear(self.d_model, self.d_model, bias=False)
        self.a_proj = nn.Linear(self.d_model, self.n_heads, bias=True)
        # sigmoid(2.0) ~ 0.88 per-step retention for multi-phrase memory.
        nn.init.constant_(self.a_proj.bias, 2.0)
        self.b_proj = nn.Linear(self.d_model, self.n_heads, bias=True)
        nn.init.constant_(self.b_proj.bias, 0.0)
        self.out_gate = nn.Linear(self.d_model, self.d_model, bias=False)
        self.group_norm = transformer.ItgptRmsNorm(self.head_dim)
        self.out_proj = nn.Linear(self.d_model, self.d_model, bias=False)
        self.out_drop = nn.Dropout(float(dropout))

        c = self.chunk_size
        self.register_buffer(
            "_strict_tril_mask",
            torch.tril(torch.ones((c, c), dtype=torch.bool), diagonal=-1).view(
                1, 1, 1, c, c
            ),
            persistent=False,
        )
        self.register_buffer(
            "_causal_tril_mask",
            torch.tril(torch.ones((c, c), dtype=torch.bool), diagonal=0).view(
                1, 1, 1, c, c
            ),
            persistent=False,
        )
        self.register_buffer(
            "_eye_c",
            torch.eye(c, dtype=torch.float32).view(1, 1, 1, c, c),
            persistent=False,
        )
        self.register_buffer(
            "_eye_dh",
            torch.eye(self.head_dim, dtype=torch.float32).view(
                1, 1, 1, self.head_dim, self.head_dim
            ),
            persistent=False,
        )
        self._compiled_prep: Any = None
        self._compiled_finish_output: Any = None
        self._compiled_scan: Any = None
        self._disable_compiled_wy_fallback: bool = False

    @staticmethod
    def _l2_norm(x: torch.Tensor) -> torch.Tensor:
        """Smoothly L2-normalize along the last dim, preserving exact zeros."""
        return x * torch.rsqrt((x * x).sum(dim=-1, keepdim=True) + 1e-6)

    def _prep_impl(
        self,
        x: torch.Tensor,
        valid_mask: torch.Tensor | None = None,
        *,
        blhd: bool = False,
        tc_dtype: torch.dtype | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Project and mask ``(q, k, v, log_a, beta)`` for the Delta scan."""
        b, seq_len, _ = x.shape
        if (
            isinstance(self.q_proj, nn.Linear)
            and isinstance(self.k_proj, nn.Linear)
            and isinstance(self.v_proj, nn.Linear)
        ):
            qkv_w = torch.cat(
                (self.q_proj.weight, self.k_proj.weight, self.v_proj.weight),
                dim=0,
            ).to(x.dtype)
            qkv_5d = nn_func.linear(x, qkv_w).view(
                b, seq_len, 3, self.n_heads, self.head_dim
            )
            q_raw, k_raw, v = (
                qkv_5d.permute(2, 0, 1, 3, 4) if blhd else qkv_5d.permute(2, 0, 3, 1, 4)
            )
        else:
            q_raw = self.q_proj(x).view(b, seq_len, self.n_heads, self.head_dim)
            k_raw = self.k_proj(x).view(b, seq_len, self.n_heads, self.head_dim)
            v = self.v_proj(x).view(b, seq_len, self.n_heads, self.head_dim)
            if not blhd:
                q_raw = q_raw.transpose(1, 2)
                k_raw = k_raw.transpose(1, 2)
                v = v.transpose(1, 2)
        q = self._l2_norm(q_raw.float())
        k = self._l2_norm(k_raw.float())
        if tc_dtype is not None:
            q = q.to(tc_dtype)
            k = k.to(tc_dtype)
            if v.dtype != tc_dtype:
                v = v.to(tc_dtype)
        if isinstance(self.a_proj, nn.Linear) and isinstance(self.b_proj, nn.Linear):
            ab_w = torch.cat((self.a_proj.weight, self.b_proj.weight), dim=0).to(
                x.dtype
            )
            ab_b = (
                torch.cat((self.a_proj.bias, self.b_proj.bias), dim=0).to(x.dtype)
                if self.a_proj.bias is not None and self.b_proj.bias is not None
                else None
            )
            a_raw, b_raw = nn_func.linear(x, ab_w, ab_b).chunk(2, dim=-1)
            log_a = nn_func.logsigmoid(a_raw.float())
            beta = torch.sigmoid(b_raw.float())
        else:
            log_a = nn_func.logsigmoid(self.a_proj(x).float())
            beta = torch.sigmoid(self.b_proj(x).float())
        if not blhd:
            log_a = log_a.transpose(1, 2)
            beta = beta.transpose(1, 2)
        if valid_mask is not None:
            vm3 = (
                valid_mask.to(torch.bool).view(b, seq_len, 1)
                if blhd
                else valid_mask.to(torch.bool).view(b, 1, seq_len)
            )
            vm4 = vm3.unsqueeze(-1)
            q = q.masked_fill(~vm4, 0.0)
            k = k.masked_fill(~vm4, 0.0)
            v = v.masked_fill(~vm4, 0.0)
            log_a = log_a.masked_fill(~vm3, 0.0)
            beta = beta.masked_fill(~vm3, 0.0)
        return q, k, v, log_a, beta

    def _prep(
        self,
        x: torch.Tensor,
        *,
        valid_mask: torch.Tensor | None = None,
        blhd: bool = False,
        tc_dtype: torch.dtype | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Project and mask ``(q, k, v, log_a, beta)`` for the Delta scan."""
        if (
            self._compiled_prep is not None
            and not torch.compiler.is_compiling()
            and int(x.shape[1]) > 1
        ):
            runtime.mark_dynamic_dims(x, (0, 1))
            runtime.mark_dynamic_dims(valid_mask, (0, 1))
            if blhd:
                return self._compiled_prep(x, valid_mask, blhd=True, tc_dtype=tc_dtype)
            return self._compiled_prep(x, valid_mask)
        return self._prep_impl(x, valid_mask, blhd=blhd, tc_dtype=tc_dtype)

    def _finish_output_impl(
        self,
        o: torch.Tensor,
        x: torch.Tensor,
        *,
        blhd: bool = False,
    ) -> torch.Tensor:
        """Apply zero-bias RMSNorm, SiLU/sigmoid output gating, and projection."""
        b, seq_len, _ = x.shape
        dev_type = _resolve_device_type(x)
        o_in = (
            o.float() if (x.dtype == torch.float32 and o.dtype != torch.float32) else o
        )
        with torch.amp.autocast(device_type=dev_type, enabled=False):
            o_norm = self.group_norm(o_in)
        o_cast = o_norm.to(x.dtype)
        o_flat = (
            o_cast.reshape(b, seq_len, self.d_model)
            if blhd
            else o_cast.transpose(1, 2).reshape(b, seq_len, self.d_model)
        )
        gated = o_flat * torch.sigmoid(self.out_gate(x))
        return self.out_drop(self.out_proj(gated))

    def _finish_output(
        self,
        o: torch.Tensor,
        x: torch.Tensor,
        *,
        blhd: bool = False,
    ) -> torch.Tensor:
        """Apply zero-bias RMSNorm, SiLU/sigmoid output gating, and projection."""
        if (
            self._compiled_finish_output is not None
            and not torch.compiler.is_compiling()
            and int(x.shape[1]) > 1
        ):
            runtime.mark_dynamic_dims(o, (0, 1) if blhd else (0, 2))
            runtime.mark_dynamic_dims(x, (0, 1))
            if blhd:
                return self._compiled_finish_output(o, x, blhd=True)
            return self._compiled_finish_output(o, x)
        return self._finish_output_impl(o, x, blhd=blhd)

    def _run_scan(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        log_a: torch.Tensor,
        beta: torch.Tensor,
        *,
        chunk_size: int,
        strict_tril_mask: torch.Tensor,
        causal_tril_mask: torch.Tensor,
        eye_c: torch.Tensor,
        eye_dh: torch.Tensor,
        blhd: bool = False,
    ) -> torch.Tensor:
        """Execute chunked WY DeltaNet scan via ``fla-core`` or compiled WY fallback."""
        global _FLA_RUNTIME_DISABLED
        use_fla, tc_dtype = _supports_fla_deltanet(q, v, blhd=blhd)
        if use_fla:
            try:
                return _run_fla_deltanet_scan(q, k, v, log_a, beta, tc_dtype, blhd=blhd)
            except Exception as exc:
                if not _is_fla_fallback_error(exc):
                    raise
                _FLA_RUNTIME_DISABLED = True
        if blhd:
            q = q.transpose(1, 2)
            k = k.transpose(1, 2)
            v = v.transpose(1, 2)
            log_a = log_a.transpose(1, 2)
            beta = beta.transpose(1, 2)
        scan_fn: Any = (
            _run_eager_wy_deltanet_scan
            if (self._disable_compiled_wy_fallback and torch.compiler.is_compiling())
            else (
                self._compiled_scan
                if (
                    self._compiled_scan is not None
                    and not torch.compiler.is_compiling()
                    and int(q.shape[2]) > 1
                )
                else _chunked_wy_deltanet_scan
            )
        )
        if scan_fn is self._compiled_scan:
            for tensor in (q, k, v, log_a, beta):
                runtime.mark_dynamic_dims(tensor, (0, 2))
        out = scan_fn(
            q,
            k,
            v,
            log_a,
            beta,
            chunk_size=chunk_size,
            strict_tril_mask=strict_tril_mask,
            causal_tril_mask=causal_tril_mask,
            eye_c=eye_c,
            eye_dh=eye_dh,
        )
        return out.transpose(1, 2) if blhd else out

    def forward(
        self,
        x: torch.Tensor,
        *,
        valid_mask: torch.Tensor | None = None,
        recurrent: bool = False,
    ) -> torch.Tensor:
        """Run chunked parallel WY Gated DeltaNet or exact recurrent check.

        Args:
            x: Input sequence ``(B, L, d_model)``.
            valid_mask: Optional boolean mask ``(B, L)`` where True denotes
                non-padded positions.
            recurrent: When True, execute step-by-step ``O(L)`` recurrence
                instead of chunked WY parallel scan.

        Returns:
            Output tensor ``(B, L, d_model)`` matching ``x`` dtype and device.
        """
        _, seq_len, _ = x.shape
        if seq_len == 0:
            return x
        if recurrent:
            q, k, v, log_a, beta = self._prep(x, valid_mask=valid_mask)
            o = gated_deltanet_recurrent_ref(q, k, v, log_a, beta)
            return self._finish_output(o, x)
        use_fla, tc_dtype = _can_use_fla_for_input(x, self.head_dim)
        q, k, v, log_a, beta = self._prep(
            x,
            valid_mask=valid_mask,
            blhd=use_fla,
            tc_dtype=tc_dtype if use_fla else None,
        )
        o = self._run_scan(
            q,
            k,
            v,
            log_a,
            beta,
            chunk_size=self.chunk_size,
            strict_tril_mask=cast(torch.Tensor, self._strict_tril_mask),
            causal_tril_mask=cast(torch.Tensor, self._causal_tril_mask),
            eye_c=cast(torch.Tensor, self._eye_c),
            eye_dh=cast(torch.Tensor, self._eye_dh),
            blhd=use_fla,
        )
        return self._finish_output(o, x, blhd=use_fla)

    def init_static_state(
        self,
        batch_size: int,
        device: torch.device,
        dtype: torch.dtype | None = None,
    ) -> dict[str, torch.Tensor]:
        """Allocate pre-sized DeltaNet recurrent matrix buffer for static-step decoding."""
        del dtype  # State buffer stays float32 to match gated_deltanet_recurrent_ref.
        return {
            "state": torch.zeros(
                (batch_size, self.n_heads, self.head_dim, self.head_dim),
                device=device,
                dtype=torch.float32,
            )
        }

    def forward_step(
        self,
        x_step: torch.Tensor,
        state: torch.Tensor | dict[str, torch.Tensor] | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | dict[str, torch.Tensor]]:
        """Run exact single-step ``O(1)`` Gated DeltaNet recurrence for free-run decoding."""
        b = int(x_step.shape[0])
        q, k, v, log_a, beta = self._prep(x_step, valid_mask=None)
        if isinstance(state, dict):
            static_buf: torch.Tensor | None = state["state"]
            cur_state = static_buf
        else:
            static_buf = None
            cur_state = (
                q.new_zeros(
                    (b, self.n_heads, self.head_dim, self.head_dim),
                    dtype=torch.float32,
                )
                if state is None
                else state.float()
            )
        dev_type = _resolve_device_type(x_step)
        with torch.amp.autocast(device_type=dev_type, enabled=False):
            g_t = torch.exp(log_a[:, :, 0].float()).unsqueeze(-1).unsqueeze(-1)
            s_decayed = cur_state * g_t
            k_t = k[:, :, 0, :].float()
            v_t = v[:, :, 0, :].float()
            beta_t = beta[:, :, 0].float().unsqueeze(-1)
            pred_t = torch.matmul(k_t.unsqueeze(-2), s_decayed).squeeze(-2)
            delta_t = beta_t * (v_t - pred_t)
            next_state = s_decayed + torch.matmul(
                k_t.unsqueeze(-1), delta_t.unsqueeze(-2)
            )
            o_t = torch.matmul(q[:, :, 0, :].float().unsqueeze(-2), next_state).squeeze(
                -2
            )
            o = o_t.unsqueeze(2)
        out = self._finish_output(o, x_step)
        if static_buf is not None:
            static_buf.copy_(next_state)
            return out, state  # type: ignore[return-value]
        return out, next_state


def bidirectional_gated_deltanet_forward(
    dn_fwd: ChunkedGatedDeltaNet,
    dn_bwd: ChunkedGatedDeltaNet,
    x: torch.Tensor,
    *,
    valid_mask: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Run forward and backward Gated DeltaNet scans in one head-packed pass.

    Concatenates forward and reversed projections along ``2 * n_heads`` so
    chunked WY factorization and Kogge-Stone prefix scans execute once for
    both directions, falling back cleanly when branch configs differ.

    Args:
        dn_fwd: Forward-direction :class:`ChunkedGatedDeltaNet`.
        dn_bwd: Backward-direction :class:`ChunkedGatedDeltaNet`.
        x: Input sequence ``(B, L, d_model)``.
        valid_mask: Optional boolean mask ``(B, L)`` with True for valid beats.

    Returns:
        Tuple ``(y_fwd, y_bwd)`` of tensors shaped ``(B, L, d_model)`` aligned
        with forward sequence order.
    """
    _, seq_len, _ = x.shape
    if seq_len == 0:
        return x, x
    bwd_in = torch.flip(x, dims=[1])
    m_rev = torch.flip(valid_mask, dims=[1]) if valid_mask is not None else None
    if (
        dn_fwd.chunk_size != dn_bwd.chunk_size
        or dn_fwd.n_heads != dn_bwd.n_heads
        or dn_fwd.head_dim != dn_bwd.head_dim
    ):
        y_fwd = dn_fwd(x, valid_mask=valid_mask)
        y_bwd = torch.flip(dn_bwd(bwd_in, valid_mask=m_rev), dims=[1])
        return y_fwd, y_bwd

    use_fla, tc_dtype = _can_use_fla_for_input(x, dn_fwd.head_dim)
    cat_dim = 2 if use_fla else 1
    fla_dt = tc_dtype if use_fla else None
    qf, kf, vf, laf, bf = dn_fwd._prep(
        x, valid_mask=valid_mask, blhd=use_fla, tc_dtype=fla_dt
    )
    qb, kb, vb, lab, bb = dn_bwd._prep(
        bwd_in, valid_mask=m_rev, blhd=use_fla, tc_dtype=fla_dt
    )
    o_all = dn_fwd._run_scan(
        torch.cat([qf, qb], dim=cat_dim),
        torch.cat([kf, kb], dim=cat_dim),
        torch.cat([vf, vb], dim=cat_dim),
        torch.cat([laf, lab], dim=cat_dim),
        torch.cat([bf, bb], dim=cat_dim),
        chunk_size=dn_fwd.chunk_size,
        strict_tril_mask=cast(torch.Tensor, dn_fwd._strict_tril_mask),
        causal_tril_mask=cast(torch.Tensor, dn_fwd._causal_tril_mask),
        eye_c=cast(torch.Tensor, dn_fwd._eye_c),
        eye_dh=cast(torch.Tensor, dn_fwd._eye_dh),
        blhd=use_fla,
    )
    o_f, o_b = o_all.split(dn_fwd.n_heads, dim=cat_dim)
    y_fwd = dn_fwd._finish_output(o_f, x, blhd=use_fla)
    y_bwd = torch.flip(dn_bwd._finish_output(o_b, bwd_in, blhd=use_fla), dims=[1])
    return y_fwd, y_bwd
