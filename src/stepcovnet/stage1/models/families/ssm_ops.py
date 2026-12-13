"""Chunked diagonal selective state-space scan ops and bidirectional SSM layers."""

from __future__ import annotations

import math
from typing import cast

import torch
from torch import nn
from torch.nn import functional as nn_func

from stepcovnet.stage1.models.baselines import transformer
from stepcovnet.stage1.models.families import common


def selective_ssm_recurrent_ref(
    u: torch.Tensor,
    delta: torch.Tensor,
    a_log: torch.Tensor,
    b_in: torch.Tensor,
    c_out: torch.Tensor,
    d_skip: torch.Tensor,
    *,
    valid_mask: torch.Tensor | None = None,
) -> torch.Tensor:
    """Compute exact sequential ``O(L)`` diagonal selective SSM recurrence in fp32.

    Evaluates ``h_t = exp(delta_t * A) * h_{t-1} + delta_t * B_t * u_t`` and
    ``y_t = sum_n(h_{t,n} * C_{t,n}) + D * u_t`` step by step as numerical
    ground truth for :func:`_chunked_diagonal_ssm_scan`.

    Args:
        u: Input sequence ``(B, L, D_inner)``.
        delta: Positive discretization step ``(B, L, D_inner)``.
        a_log: Log-magnitude diagonal decay ``(D_inner, D_state)`` or
            ``(B, D_inner, D_state)``.
        b_in: Input-dependent B tensor ``(B, L, D_state)``.
        c_out: Input-dependent C tensor ``(B, L, D_state)``.
        d_skip: Per-channel skip weight ``(D_inner,)`` or ``(B, D_inner)``.
        valid_mask: Optional boolean mask ``(B, L)``.

    Returns:
        Float32 output sequence of shape ``(B, L, D_inner)``.
    """
    batch_size, seq_len, d_inner = u.shape
    if seq_len == 0:
        return u.float()
    d_state = int(b_in.shape[-1])
    dev_type = (
        u.device.type if u.device.type in ("cuda", "cpu", "tpu", "xla") else "cpu"
    )
    with torch.amp.autocast(device_type=dev_type, enabled=False):
        uf = u.float()
        df = delta.float()
        bf = b_in.float()
        cf = c_out.float()
        a_mat = -torch.exp(a_log.float())
        if a_mat.ndim == 2:
            a_mat = a_mat.unsqueeze(0).expand(batch_size, d_inner, d_state)
        d_vec = d_skip.float()
        if d_vec.ndim == 1:
            d_vec = d_vec.unsqueeze(0).expand(batch_size, d_inner)
        if valid_mask is not None:
            vm = valid_mask.to(dtype=torch.float32).unsqueeze(-1)
            uf = uf * vm
            df = df * vm
            bf = bf * vm
            cf = cf * vm
        state = u.new_zeros((batch_size, d_inner, d_state), dtype=torch.float32)
        outs: list[torch.Tensor] = []
        for t in range(seq_len):
            dt_t = df[:, t, :]
            a_t = torch.exp((dt_t.unsqueeze(-1) * a_mat).clamp(min=-60.0, max=0.0))
            b_t = (dt_t * uf[:, t, :]).unsqueeze(-1) * bf[:, t, :].unsqueeze(-2)
            state = a_t * state + b_t
            y_t = (state * cf[:, t, :].unsqueeze(-2)).sum(dim=-1) + d_vec * uf[:, t, :]
            outs.append(y_t)
        return torch.stack(outs, dim=1)


def chunked_diagonal_ssm_scan(
    u: torch.Tensor,
    delta: torch.Tensor,
    a_log: torch.Tensor,
    b_in: torch.Tensor,
    c_out: torch.Tensor,
    d_skip: torch.Tensor,
    *,
    chunk_size: int = 16,
    valid_mask: torch.Tensor | None = None,
) -> torch.Tensor:
    """Run loop-free 2-level Kogge-Stone parallel diagonal SSM scan in fp32.

    Pure-PyTorch associative prefix scan supporting ``torch.compile(fullgraph=True)``,
    TPU XLA, and CUDA ``bf16``/``fp16`` autocast without external CUDA kernels.

    Args:
        u: Input sequence ``(B, L, D_inner)``.
        delta: Positive discretization step ``(B, L, D_inner)``.
        a_log: Log-magnitude diagonal decay ``(D_inner, D_state)`` or
            ``(B, D_inner, D_state)``.
        b_in: Input-dependent B tensor ``(B, L, D_state)``.
        c_out: Input-dependent C tensor ``(B, L, D_state)``.
        d_skip: Per-channel skip weight ``(D_inner,)`` or ``(B, D_inner)``.
        chunk_size: Positive intra-chunk scan size.
        valid_mask: Optional boolean mask ``(B, L)``.

    Returns:
        Float32 output sequence of shape ``(B, L, D_inner)``.
    """
    batch_size, seq_len, d_inner = u.shape
    if seq_len == 0:
        return u.float()
    d_state = int(b_in.shape[-1])
    c = max(1, int(chunk_size))
    pad = (c - (seq_len % c)) % c
    dev_type = (
        u.device.type if u.device.type in ("cuda", "cpu", "tpu", "xla") else "cpu"
    )
    with torch.amp.autocast(device_type=dev_type, enabled=False):
        uf = u.float()
        df = delta.float()
        bf = b_in.float()
        cf = c_out.float()
        a_mat = -torch.exp(a_log.float())
        if a_mat.ndim == 2:
            a_mat = a_mat.unsqueeze(0).expand(batch_size, d_inner, d_state)
        d_vec = d_skip.float()
        if d_vec.ndim == 1:
            d_vec = d_vec.unsqueeze(0).expand(batch_size, d_inner)

        if valid_mask is not None:
            vm = valid_mask.to(dtype=torch.float32).unsqueeze(-1)
            uf = uf * vm
            df = df * vm
            bf = bf * vm
            cf = cf * vm

        if pad > 0:
            uf = nn_func.pad(uf, (0, 0, 0, pad))
            df = nn_func.pad(df, (0, 0, 0, pad))
            bf = nn_func.pad(bf, (0, 0, 0, pad))
            cf = nn_func.pad(cf, (0, 0, 0, pad))

        total_len = seq_len + pad
        num_chunks = total_len // c

        log_a = df.unsqueeze(-1) * a_mat.unsqueeze(1)
        a_step = torch.exp(log_a.clamp(min=-60.0, max=0.0))
        b_step = (df * uf).unsqueeze(-1) * bf.unsqueeze(-2)

        a_intra = a_step.view(batch_size, num_chunks, c, d_inner, d_state)
        b_intra = b_step.view(batch_size, num_chunks, c, d_inner, d_state)
        offset = 1
        while offset < c:
            a_l = a_intra[:, :, :-offset]
            b_l = b_intra[:, :, :-offset]
            a_r = a_intra[:, :, offset:]
            b_r = b_intra[:, :, offset:]
            a_comb = a_r * a_l
            b_comb = a_r * b_l + b_r
            a_intra = torch.cat([a_intra[:, :, :offset], a_comb], dim=2)
            b_intra = torch.cat([b_intra[:, :, :offset], b_comb], dim=2)
            offset *= 2

        p_chunk = a_intra[:, :, -1]
        h_chunk = b_intra[:, :, -1]
        if num_chunks > 1:
            a_inter = p_chunk
            b_inter = h_chunk
            offset = 1
            while offset < num_chunks:
                a_l = a_inter[:, :-offset]
                b_l = b_inter[:, :-offset]
                a_r = a_inter[:, offset:]
                b_r = b_inter[:, offset:]
                a_comb = a_r * a_l
                b_comb = a_r * b_l + b_r
                a_inter = torch.cat([a_inter[:, :offset], a_comb], dim=1)
                b_inter = torch.cat([b_inter[:, :offset], b_comb], dim=1)
                offset *= 2
            h_before = torch.cat(
                [torch.zeros_like(b_inter[:, :1]), b_inter[:, :-1]], dim=1
            )
        else:
            h_before = torch.zeros_like(h_chunk)

        h_all = a_intra * h_before.unsqueeze(2) + b_intra
        h_flat = h_all.reshape(batch_size, total_len, d_inner, d_state)[:, :seq_len]
        y_scan = (h_flat * cf[:, :seq_len].unsqueeze(-2)).sum(dim=-1)
        return y_scan + uf[:, :seq_len] * d_vec.unsqueeze(1)


class SelectiveSSM(nn.Module):
    """Directional Mamba-style Selective State-Space layer with zero grounding.

    All linear and convolutional projections except ``dt_proj`` omit bias and
    post-scan normalization uses zero-bias :class:`ItgptRmsNorm`, guaranteeing
    exact ``0.00e+00`` outputs whenever ``x == 0``.

    Attributes:
        d_model: Model channel width.
        d_inner: Expanded inner state channel width.
        d_state: Diagonal state dimension per inner channel.
        dt_rank: Low-rank projection width for ``Delta(x)``.
        d_conv: Causal depthwise conv kernel width.
        chunk_size: Associative scan chunk length.
    """

    def __init__(
        self,
        d_model: int,
        *,
        d_state: int = 16,
        expand: int = 2,
        d_conv: int = 4,
        chunk_size: int = 16,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.d_model = int(d_model)
        self.d_state = int(d_state)
        self.d_inner = int(d_model) * int(expand)
        self.dt_rank = max(16, self.d_model // 8)
        self.d_conv = int(d_conv)
        self.chunk_size = int(chunk_size)

        self.in_proj = nn.Linear(self.d_model, 2 * self.d_inner, bias=False)
        self.dw_conv = nn.Conv1d(
            self.d_inner,
            self.d_inner,
            kernel_size=self.d_conv,
            padding=self.d_conv - 1,
            groups=self.d_inner,
            bias=False,
        )
        self.x_proj = nn.Linear(
            self.d_inner, self.dt_rank + 2 * self.d_state, bias=False
        )
        self.dt_proj = nn.Linear(self.dt_rank, self.d_inner, bias=True)
        a_init = (
            torch.arange(1, self.d_state + 1, dtype=torch.float32)
            .unsqueeze(0)
            .expand(self.d_inner, -1)
        )
        self.a_log = nn.Parameter(torch.log(a_init))
        self.d_skip = nn.Parameter(torch.ones(self.d_inner, dtype=torch.float32))
        self.out_norm = transformer.ItgptRmsNorm(self.d_inner)
        self.out_proj = nn.Linear(self.d_inner, self.d_model, bias=False)
        self.out_drop = nn.Dropout(float(dropout))

        common.init_linear_or_conv(self.in_proj)
        common.init_linear_or_conv(self.dw_conv)
        common.init_linear_or_conv(self.x_proj)
        common.init_linear_or_conv(self.dt_proj)
        common.init_linear_or_conv(self.out_proj)
        dt = torch.exp(torch.linspace(math.log(0.001), math.log(0.1), self.d_inner))
        inv_dt = dt + torch.log(-torch.expm1(-dt))
        if self.dt_proj.bias is not None:
            with torch.no_grad():
                self.dt_proj.bias.copy_(inv_dt)

    def _prep(
        self,
        x: torch.Tensor,
        *,
        valid_mask: torch.Tensor | None = None,
    ) -> tuple[
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
    ]:
        """Project input sequence into ``(u, z_gate, delta, b_in, c_out)``."""
        _, seq_len, _ = x.shape
        x_ssm, z_gate = self.in_proj(x).chunk(2, dim=-1)
        if valid_mask is not None:
            vm = valid_mask.to(dtype=x.dtype).unsqueeze(-1)
            x_ssm = x_ssm * vm
            z_gate = z_gate * vm
        conv_out = common.depthwise_conv1d(self.dw_conv, x_ssm.transpose(1, 2))[
            :, :, :seq_len
        ].transpose(1, 2)
        u = nn_func.silu(conv_out)
        if valid_mask is not None:
            u = u * valid_mask.to(dtype=u.dtype).unsqueeze(-1)
        x_dbl = self.x_proj(u)
        dt_in, b_in, c_out = x_dbl.split(
            [self.dt_rank, self.d_state, self.d_state], dim=-1
        )
        delta = nn_func.softplus(self.dt_proj(dt_in).float())
        return u, z_gate, delta, b_in, c_out

    def _finish_output(
        self,
        y_scan: torch.Tensor,
        z_gate: torch.Tensor,
        valid_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Apply RMSNorm, SiLU output gate, and output linear projection."""
        y_gated = self.out_norm(y_scan).to(dtype=z_gate.dtype) * nn_func.silu(z_gate)
        if valid_mask is not None:
            y_gated = y_gated * valid_mask.to(dtype=y_gated.dtype).unsqueeze(-1)
        return self.out_drop(self.out_proj(y_gated))

    def forward(
        self,
        x: torch.Tensor,
        *,
        valid_mask: torch.Tensor | None = None,
        recurrent: bool = False,
    ) -> torch.Tensor:
        """Run causal Selective SSM scan.

        Args:
            x: Input sequence ``(B, L, d_model)``.
            valid_mask: Optional boolean valid-token mask ``(B, L)``.
            recurrent: Use exact step-by-step recurrence when True.

        Returns:
            Output tensor ``(B, L, d_model)``.
        """
        if int(x.shape[1]) == 0:
            return x
        u, z_gate, delta, b_in, c_out = self._prep(x, valid_mask=valid_mask)
        if recurrent:
            y_scan = selective_ssm_recurrent_ref(
                u, delta, self.a_log, b_in, c_out, self.d_skip, valid_mask=valid_mask
            )
        else:
            y_scan = chunked_diagonal_ssm_scan(
                u,
                delta,
                self.a_log,
                b_in,
                c_out,
                self.d_skip,
                chunk_size=self.chunk_size,
                valid_mask=valid_mask,
            )
        return self._finish_output(y_scan, z_gate, valid_mask=valid_mask)


def bidirectional_selective_ssm_forward(
    ssm_fwd: SelectiveSSM,
    ssm_bwd: SelectiveSSM,
    x: torch.Tensor,
    *,
    valid_mask: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Run forward and backward Selective SSM scans in one batch-packed call.

    Args:
        ssm_fwd: Forward causal :class:`_SelectiveSSM`.
        ssm_bwd: Backward causal :class:`_SelectiveSSM`.
        x: Input sequence ``(B, L, d_model)``.
        valid_mask: Optional boolean valid-token mask ``(B, L)``.

    Returns:
        Tuple ``(y_fwd, y_bwd)`` aligned with forward sequence order.
    """
    batch_size, seq_len, _ = x.shape
    if seq_len == 0:
        return x, x
    bwd_in = torch.flip(x, dims=[1])
    m_rev = torch.flip(valid_mask, dims=[1]) if valid_mask is not None else None
    uf, zf, dtf, bf, cf = ssm_fwd._prep(x, valid_mask=valid_mask)
    ub, zb, dtb, bb, cb = ssm_bwd._prep(bwd_in, valid_mask=m_rev)

    a_pack = torch.cat(
        [
            ssm_fwd.a_log.unsqueeze(0).expand(batch_size, -1, -1),
            ssm_bwd.a_log.unsqueeze(0).expand(batch_size, -1, -1),
        ],
        dim=0,
    )
    d_pack = torch.cat(
        [
            ssm_fwd.d_skip.unsqueeze(0).expand(batch_size, -1),
            ssm_bwd.d_skip.unsqueeze(0).expand(batch_size, -1),
        ],
        dim=0,
    )
    vm_pack = (
        torch.cat([valid_mask, cast(torch.Tensor, m_rev)], dim=0)
        if valid_mask is not None
        else None
    )
    y_pack = chunked_diagonal_ssm_scan(
        torch.cat([uf, ub], dim=0),
        torch.cat([dtf, dtb], dim=0),
        a_pack,
        torch.cat([bf, bb], dim=0),
        torch.cat([cf, cb], dim=0),
        d_pack,
        chunk_size=ssm_fwd.chunk_size,
        valid_mask=vm_pack,
    )
    y_f, y_b = y_pack.split(batch_size, dim=0)
    out_fwd = ssm_fwd._finish_output(y_f, zf, valid_mask=valid_mask)
    out_bwd = torch.flip(ssm_bwd._finish_output(y_b, zb, valid_mask=m_rev), dims=[1])
    return out_fwd, out_bwd


__all__ = [
    "selective_ssm_recurrent_ref",
    "chunked_diagonal_ssm_scan",
    "SelectiveSSM",
    "bidirectional_selective_ssm_forward",
]
