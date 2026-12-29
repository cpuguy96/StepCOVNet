"""Pure-PyTorch Chunked Gated Linear Attention (GLA) sequence primitives."""

from __future__ import annotations

import contextlib
from typing import Any, cast

import torch
from torch import nn
from torch.nn import functional as nn_func

__all__ = [
    "ChunkedGatedLinearAttention",
    "bidirectional_chunked_gla_forward",
]


class ChunkedGatedLinearAttention(nn.Module):
    """Pure-PyTorch Chunked Gated Linear Attention (Yang et al., ICML 2024).

    Strictly causal multi-head linear attention with data-dependent diagonal
    decay ``exp(logsigmoid(g_proj(x)))``. Uses midpoint-anchored ``2D`` chunk
    matmuls for intra-chunk dependencies and ``float32`` recurrent state scans
    across chunks (max tensor rank ``5``, zero ``einsum``/``scatter_add``).

    Attributes:
        d_model: Model hidden width.
        n_heads: Number of attention heads.
        chunk_size: Sequence chunk length for parallel intra-chunk matmuls.
        head_dim: Per-head channel width ``d_model // n_heads``.
        q_proj: Query linear projection.
        k_proj: Key linear projection.
        v_proj: Value linear projection.
        g_proj: Forget-gate linear projection.
        out_gate: Output sigmoid gate projection.
        group_norm: Per-head output normalization layer.
        out_proj: Output linear projection.
        out_drop: Output dropout layer.
    """

    def __init__(
        self,
        d_model: int = 256,
        n_heads: int = 8,
        chunk_size: int = 16,
        dropout: float = 0.0,
    ) -> None:
        """Initialize chunked GLA projections and cached causal mask.

        Args:
            d_model: Model hidden width.
            n_heads: Number of attention heads (must divide ``d_model``).
            chunk_size: Sequence chunk length for parallel intra-chunk matmuls.
            dropout: Output projection dropout probability.

        Raises:
            ValueError: If ``d_model`` is not divisible by ``n_heads``.
        """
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
        self.g_proj = nn.Linear(self.d_model, self.d_model, bias=True)
        # sigmoid(2.0) ~ 0.88 retention per step for multi-phrase memory.
        nn.init.constant_(self.g_proj.bias, 2.0)
        self.out_gate = nn.Linear(self.d_model, self.d_model, bias=False)
        self.group_norm = nn.LayerNorm(self.head_dim)
        self.out_proj = nn.Linear(self.d_model, self.d_model, bias=False)
        self.out_drop = nn.Dropout(float(dropout))
        # Cached causal lower-triangular mask avoids per-layer/per-step GPU allocs.
        tril_mask = torch.tril(
            torch.ones((self.chunk_size, self.chunk_size), dtype=torch.bool)
        ).view(1, 1, 1, self.chunk_size, self.chunk_size)
        self.register_buffer("_tril_mask", tril_mask, persistent=False)
        self._eval_qkv_key: tuple[Any, ...] | None = None
        self._eval_qkv_w: torch.Tensor | None = None

    def train(self, mode: bool = True) -> ChunkedGatedLinearAttention:
        """Clear cached QKV weights when switching back to train mode.

        Args:
            mode: Target training mode flag.

        Returns:
            This module instance.
        """
        if mode:
            self._eval_qkv_key = None
            self._eval_qkv_w = None
        return super().train(mode)

    @staticmethod
    def _resolve_scan_mode(x: torch.Tensor) -> tuple[str, bool, torch.dtype]:
        """Resolve device type, fp16 guard flag, and scan compute dtype.

        Args:
            x: Input sequence tensor.

        Returns:
            Tuple ``(dev_type, is_fp16, compute_dtype)``.
        """
        dev_type = (
            x.device.type if x.device.type in ("cuda", "cpu", "tpu", "xla") else "cpu"
        )
        ac_enabled = torch.is_autocast_enabled(dev_type)
        ac_dtype = torch.get_autocast_dtype(dev_type) if ac_enabled else x.dtype
        is_fp16 = bool(
            (ac_enabled and ac_dtype == torch.float16)
            or (not ac_enabled and x.dtype == torch.float16)
        )
        is_bf16 = bool(
            (not is_fp16)
            and (
                (ac_enabled and ac_dtype == torch.bfloat16)
                or (not ac_enabled and x.dtype == torch.bfloat16)
            )
        )
        compute_dtype = torch.bfloat16 if is_bf16 else torch.float32
        return dev_type, is_fp16, compute_dtype

    def _prep(
        self,
        x: torch.Tensor,
        *,
        valid_mask: torch.Tensor | None = None,
        qkv_dtype: torch.dtype = torch.float32,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Project Q/K/V and log-decay gates with optional padding masking.

        Args:
            x: Input tensor ``(B, L, D)``.
            valid_mask: Optional boolean mask ``(B, L)``.
            qkv_dtype: Compute dtype for Q/K/V tensors.

        Returns:
            Tuple ``(q, k, v, log_a)`` of shape ``(B, H, L, D_h)``.
        """
        b, seq_len, _ = x.shape
        can_cache = (
            not self.training
            and not torch.is_grad_enabled()
            and not torch.compiler.is_compiling()
        )
        if can_cache:
            qkv_key = (
                x.dtype,
                self.q_proj.weight.dtype,
                self.k_proj.weight.dtype,
                self.v_proj.weight.dtype,
                self.q_proj.weight.device,
                int(self.q_proj.weight._version),
                int(self.k_proj.weight._version),
                int(self.v_proj.weight._version),
            )
            if self._eval_qkv_w is not None and self._eval_qkv_key == qkv_key:
                qkv_w = self._eval_qkv_w
            else:
                qkv_w = torch.cat(
                    (self.q_proj.weight, self.k_proj.weight, self.v_proj.weight), dim=0
                ).to(x.dtype)
                self._eval_qkv_key = qkv_key
                self._eval_qkv_w = qkv_w
        else:
            qkv_w = torch.cat(
                (self.q_proj.weight, self.k_proj.weight, self.v_proj.weight), dim=0
            ).to(x.dtype)
        q, k, v = (
            nn_func.linear(x, qkv_w)
            .view(b, seq_len, 3, self.n_heads, self.head_dim)
            .permute(2, 0, 3, 1, 4)
        )
        log_a = (
            nn_func.logsigmoid(self.g_proj(x).float())
            .view(b, seq_len, self.n_heads, self.head_dim)
            .transpose(1, 2)
        )
        scale = float(self.head_dim) ** -0.5
        q = (
            (q.to(qkv_dtype) * scale)
            if qkv_dtype == torch.bfloat16
            else (q.float() * scale)
        )
        k = k.to(qkv_dtype)
        v = v.to(qkv_dtype)
        if valid_mask is not None:
            invalid_mask = ~valid_mask.to(torch.bool).view(b, 1, seq_len, 1)
            k = k.masked_fill(invalid_mask, 0.0)
            v = v.masked_fill(invalid_mask, 0.0)
            log_a = log_a.masked_fill(invalid_mask, 0.0)
        return q, k, v, log_a

    def _finish_output(self, o: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
        """Apply fp32 group norm, sigmoid output gate, projection, and dropout.

        Args:
            o: Attention output ``(B, H, L, D_h)``.
            x: Original input ``(B, L, D)``.

        Returns:
            Projected output ``(B, L, D)``.
        """
        b, seq_len, _ = x.shape
        # Compute LayerNorm stats in fp32 so large unnormalized GLA states do
        # not overflow fp16 variance (x^2 > 65504) before normalizing.
        w = (
            self.group_norm.weight.float()
            if self.group_norm.weight is not None
            else None
        )
        bias = (
            self.group_norm.bias.float() if self.group_norm.bias is not None else None
        )
        with torch.amp.autocast(device_type=x.device.type, enabled=False):
            o_norm = nn_func.layer_norm(
                o.float(),
                self.group_norm.normalized_shape,
                w,
                bias,
                self.group_norm.eps,
            )
        o_cast = o_norm.to(x.dtype)
        o_flat = o_cast.transpose(1, 2).reshape(b, seq_len, self.d_model)
        gated = o_flat * torch.sigmoid(self.out_gate(x))
        return self.out_drop(self.out_proj(gated))

    def forward_recurrent(
        self,
        x: torch.Tensor,
        *,
        valid_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Exact step-by-step ``O(L)`` recurrent pass for parity verification.

        Args:
            x: Input sequence ``(B, L, D)``.
            valid_mask: Optional boolean mask ``(B, L)``.

        Returns:
            Output sequence ``(B, L, D)``.
        """
        b, seq_len, _ = x.shape
        dev_type, is_fp16, compute_dtype = self._resolve_scan_mode(x)
        q, k, v, log_a = self._prep(x, valid_mask=valid_mask, qkv_dtype=compute_dtype)
        # Keep fp16 autocast off for kv/exp, while accumulating bf16/fp32 state in fp32.
        scan_cm = (
            torch.amp.autocast(device_type=dev_type, enabled=False)
            if is_fp16
            else contextlib.nullcontext()
        )
        with scan_cm:
            state = q.new_zeros(
                b, self.n_heads, self.head_dim, self.head_dim, dtype=torch.float32
            )
            outs: list[torch.Tensor] = []
            for t in range(seq_len):
                a_t = torch.exp(log_a[:, :, t, :])
                kv_t = torch.matmul(
                    k[:, :, t, :].unsqueeze(-1), v[:, :, t, :].unsqueeze(-2)
                ).float()
                with torch.amp.autocast(device_type=dev_type, enabled=False):
                    state = state * a_t.unsqueeze(-1) + kv_t
                    o_t = torch.matmul(
                        q[:, :, t, :].float().unsqueeze(-2), state
                    ).squeeze(-2)
                outs.append(o_t)
            o = torch.stack(outs, dim=2)
        return self._finish_output(o, x)

    def init_static_state(
        self, batch_size: int, *, device: torch.device
    ) -> dict[str, torch.Tensor]:
        """Allocate pre-sized GLA recurrent matrix buffer for static-step decoding.

        Args:
            batch_size: Batch size ``B``.
            device: Target tensor device.

        Returns:
            State dictionary containing ``"state"``.
        """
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
        """Run exact single-step ``O(1)`` GLA recurrence for free-run decoding.

        Args:
            x_step: Single-step input ``(B, 1, D)``.
            state: Previous recurrent state tensor or static state dict.

        Returns:
            Tuple ``(out, next_state)``.
        """
        b = int(x_step.shape[0])
        dev_type, is_fp16, compute_dtype = self._resolve_scan_mode(x_step)
        q, k, v, log_a = self._prep(x_step, valid_mask=None, qkv_dtype=compute_dtype)
        if isinstance(state, dict):
            static_buf: torch.Tensor | None = state["state"]
            cur_state = static_buf
        else:
            static_buf = None
            cur_state = (
                q.new_zeros(
                    b,
                    self.n_heads,
                    self.head_dim,
                    self.head_dim,
                    dtype=torch.float32,
                )
                if state is None
                else state.float()
            )
        scan_cm = (
            torch.amp.autocast(device_type=dev_type, enabled=False)
            if is_fp16
            else contextlib.nullcontext()
        )
        with scan_cm:
            a_t = torch.exp(log_a[:, :, 0, :])
            kv_t = torch.matmul(
                k[:, :, 0, :].unsqueeze(-1), v[:, :, 0, :].unsqueeze(-2)
            ).float()
            with torch.amp.autocast(device_type=dev_type, enabled=False):
                next_state = cur_state * a_t.unsqueeze(-1) + kv_t
                o_t = torch.matmul(
                    q[:, :, 0, :].float().unsqueeze(-2), next_state
                ).squeeze(-2)
            o = o_t.unsqueeze(2)
        out = self._finish_output(o, x_step)
        if static_buf is not None:
            static_buf.copy_(next_state)
            return out, state  # type: ignore[return-value]
        return out, next_state

    def forward(
        self,
        x: torch.Tensor,
        *,
        valid_mask: torch.Tensor | None = None,
        inter_tril: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Run chunked parallel intra-chunk + inter-chunk GLA forward.

        Args:
            x: Input sequence ``(B, L, D)``.
            valid_mask: Optional boolean mask ``(B, L)``.
            inter_tril: Optional cached lower-triangular chunk mask.

        Returns:
            Output sequence ``(B, L, D)``.
        """
        _, seq_len, _ = x.shape
        if seq_len == 0:
            return x
        dev_type, is_fp16, compute_dtype = self._resolve_scan_mode(x)
        q, k, v, log_a = self._prep(x, valid_mask=valid_mask, qkv_dtype=compute_dtype)
        o = _chunked_gla_scan(
            q,
            k,
            v,
            log_a,
            seq_len=seq_len,
            chunk_size=self.chunk_size,
            n_heads=self.n_heads,
            head_dim=self.head_dim,
            tril_mask=cast(torch.Tensor, self._tril_mask),
            dev_type=dev_type,
            is_fp16=is_fp16,
            compute_dtype=compute_dtype,
            inter_tril=inter_tril,
        )
        return self._finish_output(o, x)


def _chunked_gla_scan(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    log_a: torch.Tensor,
    *,
    seq_len: int,
    chunk_size: int,
    n_heads: int,
    head_dim: int,
    tril_mask: torch.Tensor,
    dev_type: str,
    is_fp16: bool,
    compute_dtype: torch.dtype,
    inter_tril: torch.Tensor | None = None,
) -> torch.Tensor:
    """Run midpoint-anchored chunked parallel GLA scan on ``(B, H_eff, L, D_h)``.

    Args:
        q: Scaled query tensor ``(B, H_eff, L, D_h)``.
        k: Key tensor ``(B, H_eff, L, D_h)``.
        v: Value tensor ``(B, H_eff, L, D_h)``.
        log_a: Non-positive log-decay tensor ``(B, H_eff, L, D_h)``.
        seq_len: Unpadded sequence length ``L``.
        chunk_size: Intra-chunk length ``C``.
        n_heads: Effective head count ``H_eff``.
        head_dim: Per-head width ``D_h``.
        tril_mask: Cached ``(1, 1, 1, C, C)`` causal mask.
        dev_type: Autocast device type string.
        is_fp16: True when running under fp16.
        compute_dtype: Preferred tensor-core compute dtype.
        inter_tril: Optional cached ``(n_chunks, n_chunks)`` strict lower mask.

    Returns:
        Unprojected output tensor ``(B, H_eff, L, D_h)``.
    """
    b = int(q.shape[0])
    c = int(chunk_size)
    pad = (c - (seq_len % c)) % c
    # Disable autocast only for fp16 (to prevent exp(±30) overflow), allowing native
    # bf16 tensor-core intra-chunk matmuls while keeping inter-chunk state scan in fp32.
    intra_cm = (
        torch.amp.autocast(device_type=dev_type, enabled=False)
        if is_fp16
        else contextlib.nullcontext()
    )
    with intra_cm:
        if pad > 0:
            q = nn_func.pad(q, (0, 0, 0, pad))
            k = nn_func.pad(k, (0, 0, 0, pad))
            v = nn_func.pad(v, (0, 0, 0, pad))
            log_a = nn_func.pad(log_a, (0, 0, 0, pad))

        n_chunks = q.shape[2] // c
        qc = q.view(b, n_heads, n_chunks, c, head_dim)
        kc = k.view(b, n_heads, n_chunks, c, head_dim)
        vc = v.view(b, n_heads, n_chunks, c, head_dim)
        lac = log_a.view(b, n_heads, n_chunks, c, head_dim)

        # Midpoint-anchored exp(±30) q_scaled @ k_scaled stays fp32 on all devices so
        # 7-bit bf16 mantissas never break diagonal i==j cancellation in dL/dlog_a
        # (verified bf16_intra adds 2.5-37.6% L2 error on sharper-decay heads).
        # Bounded-decay matmuls (o_intra, kv_chunk) use native bf16 tensor cores when
        # outer autocast is bf16.
        with torch.amp.autocast(device_type=dev_type, enabled=False):
            qc_f = qc.float()
            kc_f = kc.float()
            g_cum = torch.cumsum(lac, dim=3)
            g_mid = g_cum[:, :, :, c // 2 : c // 2 + 1, :].detach()
            exp_rel = torch.exp((g_cum - g_mid).clamp(-30.0, 30.0))
            q_scaled = qc_f * exp_rel
            k_scaled = kc_f * (1.0 / exp_rel)
            attn_intra = torch.matmul(q_scaled, k_scaled.transpose(-2, -1))
            attn_intra = attn_intra.masked_fill(~tril_mask, 0.0)
            g_end = g_cum[:, :, :, -1, :]
            k_decay = kc_f * torch.exp((g_end.unsqueeze(3) - g_cum).clamp(min=-60.0))
            q_decay_f = qc_f * torch.exp(g_cum.clamp(min=-60.0))

        o_intra = torch.matmul(attn_intra.to(compute_dtype), vc)
        if n_chunks == 1:
            return o_intra.float().reshape(b, n_heads, n_chunks * c, head_dim)[
                :, :, :seq_len, :
            ]
        kv_chunk = torch.matmul(k_decay.to(compute_dtype).transpose(-2, -1), vc)

    del inter_tril
    with torch.amp.autocast(device_type=dev_type, enabled=False):
        # Parallel O(log n_chunks) Kogge-Stone associative inter-chunk state scan
        # over (B, H, n_chunks - 1, D_h, D_h). Eliminates the rank-5 (n_chunks, n_chunks)
        # decay matrix, both 5D (0, 1, 3, 2, 4) layout-transpose copies, and tiny
        # MXU-padded matmuls on TPU v5e-1.
        d_prev = torch.exp(g_end[:, :, :-1, :].clamp(min=-60.0))
        kv_acc = kv_chunk[:, :, :-1, :, :].float()
        n_prev = n_chunks - 1
        offset = 1
        while offset < n_prev:
            d_r = d_prev[:, :, offset:, :]
            kv_new = (
                d_r.unsqueeze(-1) * kv_acc[:, :, :-offset, :, :]
                + kv_acc[:, :, offset:, :, :]
            )
            d_new = d_prev[:, :, :-offset, :] * d_r
            kv_acc = torch.cat([kv_acc[:, :, :offset, :, :], kv_new], dim=2)
            d_prev = torch.cat([d_prev[:, :, :offset, :], d_new], dim=2)
            offset *= 2

        if compute_dtype == torch.bfloat16:
            o_inter_tail = torch.matmul(
                q_decay_f[:, :, 1:].to(compute_dtype), kv_acc.to(compute_dtype)
            ).float()
        else:
            o_inter_tail = torch.matmul(q_decay_f[:, :, 1:], kv_acc)
        o_inter = torch.cat(
            [torch.zeros_like(o_inter_tail[:, :, :1, :]), o_inter_tail], dim=2
        )
        return (o_intra.float() + o_inter).reshape(b, n_heads, n_chunks * c, head_dim)[
            :, :, :seq_len, :
        ]


def bidirectional_chunked_gla_forward(
    gla_fwd: ChunkedGatedLinearAttention,
    gla_bwd: ChunkedGatedLinearAttention,
    x: torch.Tensor,
    *,
    valid_mask: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Run paired forward/reverse GLA scans packed into one ``2 * H`` scan.

    Preserves exact per-direction weights and LayerNorm/output projections while
    halving chunked GLA scan kernel/XLA op launches compared to invoking
    ``gla_fwd`` and ``gla_bwd`` separately.

    Args:
        gla_fwd: Forward-direction :class:`ChunkedGatedLinearAttention`.
        gla_bwd: Reverse-direction :class:`ChunkedGatedLinearAttention`.
        x: Input sequence ``(B, L, D)``.
        valid_mask: Optional boolean mask ``(B, L)``.

    Returns:
        Tuple ``(fwd_out, bwd_out)`` both in forward sequence order ``(B, L, D)``.
    """
    _, seq_len, _ = x.shape
    if seq_len == 0:
        return x, x
    bwd_in = torch.flip(x, dims=[1])
    m_rev = torch.flip(valid_mask, dims=[1]) if valid_mask is not None else None
    if (
        gla_fwd.chunk_size != gla_bwd.chunk_size
        or gla_fwd.n_heads != gla_bwd.n_heads
        or gla_fwd.head_dim != gla_bwd.head_dim
    ):
        return (
            gla_fwd(x, valid_mask=valid_mask),
            torch.flip(gla_bwd(bwd_in, valid_mask=m_rev), dims=[1]),
        )

    dev_type, is_fp16, compute_dtype = gla_fwd._resolve_scan_mode(x)
    qf, kf, vf, la_f = gla_fwd._prep(x, valid_mask=valid_mask, qkv_dtype=compute_dtype)
    qb, kb, vb, la_b = gla_bwd._prep(bwd_in, valid_mask=m_rev, qkv_dtype=compute_dtype)
    o_pack = _chunked_gla_scan(
        torch.cat([qf, qb], dim=1),
        torch.cat([kf, kb], dim=1),
        torch.cat([vf, vb], dim=1),
        torch.cat([la_f, la_b], dim=1),
        seq_len=seq_len,
        chunk_size=gla_fwd.chunk_size,
        n_heads=2 * gla_fwd.n_heads,
        head_dim=gla_fwd.head_dim,
        tril_mask=cast(torch.Tensor, gla_fwd._tril_mask),
        dev_type=dev_type,
        is_fp16=is_fp16,
        compute_dtype=compute_dtype,
    )
    o_f, o_b = o_pack.split(gla_fwd.n_heads, dim=1)
    fwd_out = gla_fwd._finish_output(o_f, x)
    bwd_out = torch.flip(gla_bwd._finish_output(o_b, bwd_in), dims=[1])
    return fwd_out, bwd_out
