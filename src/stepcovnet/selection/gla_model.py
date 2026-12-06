"""4th and 5th selection model families: GLA Hybrid and K4 Regular-Rep GLA.

Provides:
- :class:`K4EquivariantLinear`: Exact Klein-4 regular-representation layer.
- :class:`K4EquivariantHead`: Orbit-shared 256-class output head with exact
  Klein-4 stabilizer averaging (100 orbits -> ~2.56x head parameter sharing).
- :class:`ChunkedGatedLinearAttention`: Pure-PyTorch chunked GLA (Yang et al.,
  ICML 2024) using midpoint-anchored ``2D`` matmuls, non-positive ``logsigmoid``
  gates, max 5D tensors, and ``float32`` state scans (CPU/CUDA/TPU ``bf16`` safe).
- :class:`LocalCausalAttentionBlock`: Sliding-window causal self-attention +
  FiLM + SiLU FFN block.
- :class:`GlaHybridSelectionModel`: 2:1 GLA/LocalAttn sequence selection model
  matching the :class:`stepcovnet.selection.models.ItgptSelectionModel` forward
  contract cleanly with ``BiAudio``, ``MotifV3``, and ``FullSongCausalMemory``.
- :class:`K4StreamGlaSelectionModel`: 5th orthogonal family operating on 4
  exact Klein-4 regular-representation streams ``(B, L, 4, D_g)`` with
  cross-stream :class:`K4EquivariantLinear` FFNs and :class:`K4EquivariantHead`.
"""

from __future__ import annotations

import contextlib
import math
from typing import Any, cast

import torch
from torch import nn
from torch.nn import functional as nn_func

from stepcovnet.itgpt import transformer as itgpt_tx
from stepcovnet.selection import constants, models


class K4EquivariantLinear(nn.Module):
    """Exact Klein-4 regular-representation equivariant linear layer.

    Maps ``(..., 4, in_channels) -> (..., 4, out_channels)`` using four tied
    basis weight blocks indexed by the Klein-4 Cayley table ``a ^ b`` so that
    ``f(g * x) == g * f(x)`` holds across all ``g in K4``.

    Args:
        in_channels: Per-group-stream input feature width.
        out_channels: Per-group-stream output feature width.
        bias: Include a group-shared bias vector of length ``out_channels``.
    """

    cayley: torch.Tensor

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        *,
        bias: bool = True,
    ) -> None:
        super().__init__()
        self.in_channels = int(in_channels)
        self.out_channels = int(out_channels)
        if self.in_channels < 1 or self.out_channels < 1:
            raise ValueError("in_channels and out_channels must be >= 1")
        self.weight = nn.Parameter(torch.empty(4, self.in_channels, self.out_channels))
        nn.init.kaiming_uniform_(
            self.weight.view(4 * self.in_channels, self.out_channels),
            a=math.sqrt(5),
        )
        self.bias: nn.Parameter | None = (
            nn.Parameter(torch.zeros(self.out_channels)) if bias else None
        )
        cayley = torch.tensor(
            [[a ^ b for b in range(4)] for a in range(4)], dtype=torch.long
        )
        self.register_buffer("cayley", cayley, persistent=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Apply exact K4-equivariant linear transformation to ``(..., 4, in_c)``."""
        w_blocks = self.weight[self.cayley]  # (4_a, 4_b, in_c, out_c)
        w_mat = w_blocks.permute(1, 2, 0, 3).reshape(
            4 * self.in_channels, 4 * self.out_channels
        )
        orig_shape = x.shape[:-2]
        x_flat = x.reshape(*orig_shape, 4 * self.in_channels)
        bias_flat = (
            self.bias.unsqueeze(0).expand(4, self.out_channels).reshape(-1).to(x.dtype)
            if self.bias is not None
            else None
        )
        out = nn_func.linear(x_flat, w_mat.t().to(x.dtype), bias_flat)
        return out.reshape(*orig_shape, 4, self.out_channels)


class K4EquivariantHead(nn.Module):
    """Exact Klein-4 equivariant 256-class output head via orbit tying.

    Partitions the 256 arrow classes into 100 Klein-4 orbits and applies exact
    stabilizer averaging so self-symmetric classes (e.g., blank, ``L+R``,
    ``D+U``) remain strictly invariant under their stabilizing subgroup while
    all classes transform equivariantly across ``m in {0, 1, 2, 3}``.

    Accepts either 4-stream representations ``(..., 4, hidden_channels)`` (exact
    $K_4$ equivariance) or flattened representations ``(..., in_dim)`` when
    adapted to a standard scalar-width decoder hidden vector.

    Args:
        hidden_channels: Per-group-stream width ``D_g``.
        in_dim: Optional decoder hidden dimension when feeding ungrouped
            ``(..., in_dim)`` tensors directly; if ``None``, accepts
            ``(..., 4, hidden_channels)`` or ``(..., 4 * hidden_channels)``.
        bias: Include per-orbit shared bias parameters.
    """

    cls_to_orbit: torch.Tensor
    stab_mix: torch.Tensor

    def __init__(
        self,
        hidden_channels: int,
        *,
        in_dim: int | None = None,
        bias: bool = True,
    ) -> None:
        super().__init__()
        self.hidden_channels = int(hidden_channels)
        if self.hidden_channels < 1:
            raise ValueError(f"hidden_channels must be >= 1, got {hidden_channels}")
        self.in_dim = int(in_dim) if in_dim is not None else None
        self.in_proj: nn.Linear | None = None
        if self.in_dim is not None and self.in_dim != 4 * self.hidden_channels:
            in_proj = nn.Linear(self.in_dim, 4 * self.hidden_channels)
            nn.init.normal_(in_proj.weight, std=0.02)
            nn.init.zeros_(in_proj.bias)
            self.in_proj = in_proj

        orbits: list[int] = []
        orbit_id_of_canon: dict[int, int] = {}
        cls_to_orbit = torch.zeros(constants.N_ARROW_CLASSES, dtype=torch.long)
        stab_mix = torch.zeros(constants.N_ARROW_CLASSES, 4, 4, dtype=torch.float32)

        for c in range(constants.N_ARROW_CLASSES):
            canon = min(int(constants.MIRROR_TABLES[m, c]) for m in range(4))
            if canon not in orbit_id_of_canon:
                orbit_id_of_canon[canon] = len(orbits)
                orbits.append(canon)
            cls_to_orbit[c] = orbit_id_of_canon[canon]
            stab = [g for g in range(4) if int(constants.MIRROR_TABLES[g, canon]) == c]
            inv_s = 1.0 / float(len(stab))
            for g in stab:
                for h in range(4):
                    stab_mix[c, g ^ h, h] += inv_s

        self.n_orbits = len(orbits)
        self.register_buffer("cls_to_orbit", cls_to_orbit, persistent=False)
        self.register_buffer("stab_mix", stab_mix, persistent=False)
        self.orbit_weight = nn.Parameter(
            torch.empty(self.n_orbits, 4, self.hidden_channels)
        )
        nn.init.normal_(self.orbit_weight, std=0.02)
        self.orbit_bias: nn.Parameter | None = (
            nn.Parameter(torch.zeros(self.n_orbits)) if bias else None
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Project ``(..., 4, D_g)`` or ``(..., in_dim)`` to ``(..., 256)`` float32 logits."""
        if x.ndim >= 2 and x.shape[-2] == 4 and x.shape[-1] == self.hidden_channels:
            z_flat = x.reshape(*x.shape[:-2], 4 * self.hidden_channels)
        elif self.in_proj is not None and x.shape[-1] == self.in_dim:
            z_flat = self.in_proj(x)
        elif x.shape[-1] == 4 * self.hidden_channels:
            z_flat = x
        else:
            raise ValueError(
                f"Expected shape (..., 4, {self.hidden_channels}), "
                f"(..., {4 * self.hidden_channels}), or in_dim={self.in_dim}, "
                f"got {tuple(x.shape)}"
            )

        w_gathered = self.orbit_weight[self.cls_to_orbit]  # (256, 4, D_g)
        w_cls = torch.bmm(self.stab_mix.to(w_gathered.dtype), w_gathered)
        w_flat = w_cls.reshape(constants.N_ARROW_CLASSES, 4 * self.hidden_channels)
        b_cls = (
            self.orbit_bias[self.cls_to_orbit].to(z_flat.dtype)
            if self.orbit_bias is not None
            else None
        )
        return nn_func.linear(z_flat, w_flat.to(z_flat.dtype), b_cls).float()


class ChunkedGatedLinearAttention(nn.Module):
    """Pure-PyTorch Chunked Gated Linear Attention (Yang et al., ICML 2024).

    Strictly causal multi-head linear attention with data-dependent diagonal
    decay ``exp(logsigmoid(g_proj(x)))``. Uses midpoint-anchored ``2D`` chunk
    matmuls for intra-chunk dependencies and ``float32`` recurrent state scans
    across chunks (max tensor rank ``5``, zero ``einsum``/``scatter_add``).

    Args:
        d_model: Model hidden width.
        n_heads: Number of attention heads (must divide ``d_model``).
        chunk_size: Sequence chunk length for parallel intra-chunk matmuls.
        dropout: Output projection dropout probability.
    """

    def __init__(
        self,
        d_model: int = 256,
        n_heads: int = 8,
        chunk_size: int = 16,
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

    @staticmethod
    def _resolve_scan_mode(x: torch.Tensor) -> tuple[str, bool, torch.dtype]:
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
        b, seq_len, _ = x.shape
        qkv_w = torch.cat(
            (self.q_proj.weight, self.k_proj.weight, self.v_proj.weight), dim=0
        )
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
            vm = valid_mask.to(torch.bool).view(b, 1, seq_len, 1)
            k = k.masked_fill(~vm, 0.0)
            v = v.masked_fill(~vm, 0.0)
            log_a = log_a.masked_fill(~vm, 0.0)
        return q, k, v, log_a

    def _finish_output(self, o: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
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
        """Exact step-by-step ``O(L)`` recurrent pass for parity verification."""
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
        """Allocate pre-sized GLA recurrent matrix buffer for static-step decoding."""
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
        """Run exact single-step ``O(1)`` GLA recurrence for free-run decoding."""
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
        """Run chunked parallel intra-chunk + inter-chunk GLA forward."""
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
    """Run midpoint-anchored chunked parallel GLA scan on ``(B, H_eff, L, D_h)``."""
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

        # Midpoint-anchored exp(±30) q_scaled @ k_scaled stays fp32 so 7-bit bf16
        # mantissas never suffer ±exp(16) cancellation; bounded-decay matmuls
        # (o_intra, kv_chunk) use native bf16 tensor cores when outer autocast is bf16.
        with torch.amp.autocast(device_type=dev_type, enabled=False):
            qc_f = qc.float()
            kc_f = kc.float()
            g_cum = torch.cumsum(lac, dim=3)
            g_mid = g_cum[:, :, :, c // 2 : c // 2 + 1, :].detach()
            q_scaled = qc_f * torch.exp((g_cum - g_mid).clamp(-30.0, 30.0))
            k_scaled = kc_f * torch.exp((g_mid - g_cum).clamp(-30.0, 30.0))
            attn_intra = torch.matmul(q_scaled, k_scaled.transpose(-2, -1))
            attn_intra = attn_intra.masked_fill(~tril_mask, 0.0)
            g_end = g_cum[:, :, :, -1, :]
            k_decay = kc_f * torch.exp((g_end.unsqueeze(3) - g_cum).clamp(min=-60.0))
            q_decay_f = qc_f * torch.exp(g_cum.clamp(min=-60.0))

        o_intra = torch.matmul(attn_intra.to(compute_dtype), vc)
        kv_chunk = torch.matmul(k_decay.to(compute_dtype).transpose(-2, -1), vc)

    with torch.amp.autocast(device_type=dev_type, enabled=False):
        # Parallel 1-matmul inter-chunk state scan (max tensor rank 5, zero loops):
        # state_t = sum_{j < t} exp(sum_{m=j+1}^{t-1} g_end_m) * kv_j
        log_d = torch.cumsum(g_end.clamp(min=-60.0), dim=2)
        log_d_k = log_d.permute(0, 1, 3, 2)
        log_d_prev = nn_func.pad(log_d_k[:, :, :, :-1], (1, 0))
        diff = log_d_prev.unsqueeze(-1) - log_d_k.unsqueeze(-2)
        inter_mask = (
            inter_tril
            if inter_tril is not None
            else torch.tril(
                torch.ones((n_chunks, n_chunks), device=q.device, dtype=torch.bool),
                diagonal=-1,
            )
        )
        decay_mat = torch.where(
            inter_mask, torch.exp(diff.clamp(min=-60.0, max=0.0)), 0.0
        )
        kv_p = kv_chunk.float().permute(0, 1, 3, 2, 4)
        if compute_dtype == torch.bfloat16:
            states_c = torch.matmul(
                decay_mat.to(compute_dtype), kv_p.to(compute_dtype)
            ).permute(0, 1, 3, 2, 4)
            o_inter = torch.matmul(q_decay_f.to(compute_dtype), states_c).float()
        else:
            states = (
                torch.matmul(decay_mat.to(compute_dtype), kv_p.to(compute_dtype))
                .float()
                .permute(0, 1, 3, 2, 4)
            )
            o_inter = torch.matmul(q_decay_f, states)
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


class _LocalCausalAttention(nn.Module):
    """Sliding-window causal multi-head self-attention."""

    _win_mask: torch.Tensor
    _win_self_mask: torch.Tensor

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        *,
        window_size: int = 32,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        self.d_model = int(d_model)
        self.n_heads = int(n_heads)
        self.window_size = max(1, int(window_size))
        if self.d_model % self.n_heads != 0:
            raise ValueError(
                f"d_model={self.d_model} must be divisible by n_heads={self.n_heads}"
            )
        self.head_dim = self.d_model // self.n_heads
        self.dropout = float(dropout)
        self.qkv = nn.Linear(self.d_model, 3 * self.d_model, bias=False)
        self.out_proj = nn.Linear(self.d_model, self.d_model, bias=False)
        self.out_drop = nn.Dropout(self.dropout)
        w = self.window_size
        qi = torch.arange(w)[:, None]
        kj = torch.arange(2 * w)[None, :]
        diff = w + qi - kj
        self.register_buffer(
            "_win_mask",
            ((diff >= 0) & (diff < w)).view(1, 1, 1, w, 2 * w),
            persistent=False,
        )
        self.register_buffer(
            "_win_self_mask",
            (diff == 0).view(1, 1, 1, w, 2 * w),
            persistent=False,
        )

    def forward(
        self,
        x: torch.Tensor,
        *,
        valid_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        b, seq_len, _ = x.shape
        if seq_len == 0:
            return x
        q, k, v = (
            self.qkv(x)
            .view(b, seq_len, 3, self.n_heads, self.head_dim)
            .permute(2, 0, 3, 1, 4)
        )
        w = self.window_size
        if seq_len > 2 * w:
            pad_r = (w - (seq_len % w)) % w
            padded_len = seq_len + pad_r
            n_chunks = padded_len // w
            q_pad = nn_func.pad(q, (0, 0, 0, pad_r)) if pad_r > 0 else q
            q_c = q_pad.view(b, self.n_heads, n_chunks, w, self.head_dim)
            k_w = nn_func.pad(k, (0, 0, w, pad_r)).unfold(2, 2 * w, w).transpose(-2, -1)
            v_w = nn_func.pad(v, (0, 0, w, pad_r)).unfold(2, 2 * w, w).transpose(-2, -1)
            key_pos = (torch.arange(n_chunks, device=x.device) * w)[
                :, None
            ] + torch.arange(2 * w, device=x.device)[None, :]
            key_in_bounds = ((key_pos >= w) & (key_pos < (w + seq_len))).view(
                1, 1, n_chunks, 1, 2 * w
            )
            mask_c = self._win_mask & key_in_bounds
            if valid_mask is not None:
                vm_pad = nn_func.pad(valid_mask.to(torch.bool), (w, pad_r), value=False)
                vm_k = vm_pad.unfold(1, 2 * w, w).view(b, 1, n_chunks, 1, 2 * w)
                vm_q = vm_pad[:, w:].view(b, 1, n_chunks, w, 1)
                mask_c = (mask_c & vm_k) | (self._win_self_mask & (~vm_q))
            elif pad_r > 0:
                q_in_bounds = (
                    torch.arange(padded_len, device=x.device) < seq_len
                ).view(1, 1, n_chunks, w, 1)
                mask_c = mask_c | (self._win_self_mask & (~q_in_bounds))
            scores = torch.matmul(q_c, k_w.transpose(-2, -1)) * (
                float(self.head_dim) ** -0.5
            )
            scores = scores.float().masked_fill(~mask_c, -1e9)
            probs = nn_func.softmax(scores, dim=-1).to(q.dtype)
            if self.training and self.dropout > 0.0:
                probs = nn_func.dropout(probs, p=self.dropout, training=True)
            out = torch.matmul(probs, v_w).reshape(
                b, self.n_heads, padded_len, self.head_dim
            )
            if pad_r > 0:
                out = out[:, :, :seq_len, :]
        else:
            idx = torch.arange(seq_len, device=x.device)
            diff = idx[:, None] - idx[None, :]
            keep = (diff >= 0) & (diff < w)
            if valid_mask is not None:
                vm = valid_mask.to(torch.bool)
                diag = torch.eye(seq_len, device=x.device, dtype=torch.bool).view(
                    1, 1, seq_len, seq_len
                )
                # Ensure padded query rows keep self-attention slot so softmax never NaNs.
                attn_mask = (
                    keep.view(1, 1, seq_len, seq_len) & vm.view(b, 1, 1, seq_len)
                ) | (diag & (~vm.view(b, 1, seq_len, 1)))
            else:
                attn_mask = keep
            out = models._tpu_or_sdpa_attention(
                q,
                k,
                v,
                attn_mask=attn_mask,
                dropout_p=self.dropout,
                training=self.training,
            )
        out_flat = out.transpose(1, 2).reshape(b, seq_len, self.d_model)
        return self.out_drop(self.out_proj(out_flat))

    def init_static_kv(
        self,
        batch_size: int,
        *,
        device: torch.device,
        dtype: torch.dtype,
    ) -> dict[str, torch.Tensor]:
        """Allocate circular sliding-window KV buffers for static-step decoding."""
        cap = max(1, int(self.window_size))
        return {
            "k": torch.zeros(
                (batch_size, self.n_heads, cap, self.head_dim),
                device=device,
                dtype=dtype,
            ),
            "v": torch.zeros(
                (batch_size, self.n_heads, cap, self.head_dim),
                device=device,
                dtype=dtype,
            ),
            "step_of_slot": torch.full(
                (cap,),
                -1,
                device=device,
                dtype=torch.long,
            ),
        }

    def forward_step(
        self,
        x_step: torch.Tensor,
        kv_cache: tuple[torch.Tensor, torch.Tensor]
        | dict[str, torch.Tensor]
        | None = None,
        *,
        pos_idx: int | torch.Tensor = 0,
    ) -> tuple[
        torch.Tensor, tuple[torch.Tensor, torch.Tensor] | dict[str, torch.Tensor]
    ]:
        """Run exact single-step sliding-window causal attention for decoding."""
        b, seq_len, _ = x_step.shape
        q, k, v = (
            self.qkv(x_step)
            .view(b, seq_len, 3, self.n_heads, self.head_dim)
            .permute(2, 0, 3, 1, 4)
        )
        if isinstance(kv_cache, dict):
            k_buf = kv_cache["k"]
            v_buf = kv_cache["v"]
            step_of_slot = kv_cache["step_of_slot"]
            cap = int(k_buf.shape[-2])
            pos_t = (
                pos_idx.to(device=k_buf.device, dtype=torch.long)
                if isinstance(pos_idx, torch.Tensor)
                else torch.tensor(int(pos_idx), device=k_buf.device, dtype=torch.long)
            )
            slot = (pos_t % cap).view(1)
            k_buf.index_copy_(2, slot, k.to(k_buf.dtype))
            v_buf.index_copy_(2, slot, v.to(v_buf.dtype))
            step_of_slot.index_copy_(0, slot, pos_t.view(1))
            valid = (
                (step_of_slot >= 0)
                & (step_of_slot <= pos_t)
                & (step_of_slot > (pos_t - cap))
            )
            out = models._tpu_or_sdpa_attention(
                q,
                k_buf.to(q.dtype),
                v_buf.to(q.dtype),
                attn_mask=valid.view(1, 1, 1, cap),
                dropout_p=self.dropout,
                training=self.training,
            )
            out_flat = out.transpose(1, 2).reshape(b, seq_len, self.d_model)
            return self.out_drop(self.out_proj(out_flat)), kv_cache

        if kv_cache is not None:
            k_prev, v_prev = kv_cache
            k = torch.cat((k_prev, k), dim=-2)
            v = torch.cat((v_prev, v), dim=-2)
        if int(k.shape[-2]) > self.window_size:
            k = k[:, :, -self.window_size :, :]
            v = v[:, :, -self.window_size :, :]
        out = nn_func.scaled_dot_product_attention(
            q,
            k,
            v,
            attn_mask=None,
            dropout_p=self.dropout if self.training else 0.0,
        )
        out_flat = out.transpose(1, 2).reshape(b, seq_len, self.d_model)
        return self.out_drop(self.out_proj(out_flat)), (k, v)


class _CausalHybridBlock(nn.Module):
    """Shared causal residual block wrapping either GLA or LocalCausalAttention."""

    def __init__(
        self,
        d_model: int,
        mixer: ChunkedGatedLinearAttention | _LocalCausalAttention,
        *,
        dropout: float = 0.0,
        use_film: bool = True,
        ff_mult: int = 3,
    ) -> None:
        super().__init__()
        self.d_model = int(d_model)
        self.use_film = bool(use_film)
        self.norm1 = itgpt_tx.ItgptRmsNorm(self.d_model)
        self.film1: models._FiLMLayer | None = (
            models._FiLMLayer(self.d_model) if self.use_film else None
        )
        self.mixer = mixer
        self.norm2 = itgpt_tx.ItgptRmsNorm(self.d_model)
        self.film2: models._FiLMLayer | None = (
            models._FiLMLayer(self.d_model) if self.use_film else None
        )
        ff_hidden = max(self.d_model, int(ff_mult) * self.d_model)
        self.ffn = nn.Sequential(
            nn.Linear(self.d_model, ff_hidden, bias=False),
            nn.SiLU(),
            nn.Dropout(float(dropout)),
            nn.Linear(ff_hidden, self.d_model, bias=False),
            nn.Dropout(float(dropout)),
        )

    def forward(
        self,
        x: torch.Tensor,
        cond: torch.Tensor | None = None,
        *,
        valid_mask: torch.Tensor | None = None,
        inter_tril: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Apply pre-norm FiLM + causal mixer + pre-norm FiLM + FFN."""
        h_in = (
            self.film1(x, cond) if (self.film1 is not None and cond is not None) else x
        )
        if isinstance(self.mixer, ChunkedGatedLinearAttention):
            mix = self.mixer(
                self.norm1(h_in), valid_mask=valid_mask, inter_tril=inter_tril
            )
        else:
            mix = self.mixer(self.norm1(h_in), valid_mask=valid_mask)
        x = x + mix
        h_ff = (
            self.film2(x, cond) if (self.film2 is not None and cond is not None) else x
        )
        return x + self.ffn(self.norm2(h_ff))

    def forward_step(
        self,
        x_step: torch.Tensor,
        cond_step: torch.Tensor | None = None,
        state: Any = None,
    ) -> tuple[torch.Tensor, Any]:
        """Apply single-step FiLM + cached/recurrent mixer + FiLM + FFN."""
        h_in = (
            self.film1(x_step, cond_step)
            if (self.film1 is not None and cond_step is not None)
            else x_step
        )
        mix, next_state = self.mixer.forward_step(self.norm1(h_in), state)
        x = x_step + mix
        h_ff = (
            self.film2(x, cond_step)
            if (self.film2 is not None and cond_step is not None)
            else x
        )
        return x + self.ffn(self.norm2(h_ff)), next_state


class LocalCausalAttentionBlock(_CausalHybridBlock):
    """Sliding-window causal self-attention block with FiLM and SiLU FFN.

    Args:
        d_model: Model hidden width.
        n_heads: Attention head count.
        window_size: Causal sliding attention window length.
        dropout: Attention and FFN dropout probability.
        use_film: Enable auxiliary FiLM conditioning before attention and FFN norms.
        ff_mult: Hidden expansion factor for the SiLU FFN.
    """

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        *,
        window_size: int = 32,
        dropout: float = 0.0,
        use_film: bool = True,
        ff_mult: int = 3,
    ) -> None:
        super().__init__(
            d_model,
            _LocalCausalAttention(
                d_model,
                n_heads,
                window_size=window_size,
                dropout=dropout,
            ),
            dropout=dropout,
            use_film=use_film,
            ff_mult=ff_mult,
        )


def _resolve_divisor_heads(requested_heads: int, width: int) -> int:
    """Return the largest head count <= ``requested_heads`` dividing ``width``."""
    h = max(1, min(int(requested_heads), int(width)))
    while width % h != 0:
        h -= 1
    return h


def build_aux_k4_perm_table(
    aux_dim: int,
    *,
    hold_state_slice: tuple[int, int] | None = None,
    panel_recency_slice: tuple[int, int] | None = None,
    motif_slice: tuple[int, int] | None = None,
    foot_stance_slice: tuple[int, int] | None = None,
) -> torch.Tensor:
    """Build exact ``(4, aux_dim)`` column-permutation lookup matching ``mirror_aux``.

    Row ``m in {0, 1, 2, 3}`` yields the source aux indices for Klein-4
    symmetry ``m`` (identity, L<->R, D<->U, 180-deg rotation) bit-for-bit
    identically to :meth:`stepcovnet.selection.trainers._K4BatchMirror.mirror_aux`.
    """
    dim = int(aux_dim)
    rows: list[list[int]] = []
    for mode in constants.MIRROR_MODES:
        perm = list(range(dim))
        p_perm = constants.MIRROR_PANEL_PERMS[mode]
        b_perm = [
            p * constants.N_PANEL_STATES + s
            for p in p_perm
            for s in range(constants.N_PANEL_STATES)
        ]
        if hold_state_slice is not None:
            lo, hi = hold_state_slice
            perm[lo:hi] = [lo + p for p in p_perm]
        if panel_recency_slice is not None:
            lo, hi = panel_recency_slice
            perm[lo:hi] = [lo + p for p in p_perm]
        if motif_slice is not None:
            lo, hi = motif_slice
            perm[lo + 3 : lo + 19] = [lo + 3 + idx for idx in b_perm]
            perm[lo + 19 : lo + 35] = [lo + 19 + idx for idx in b_perm]
            if (hi - lo) >= constants.MOTIF_V2_FEATURE_DIM:
                perm[lo + 48 : lo + 64] = [lo + 48 + idx for idx in b_perm]
                perm[lo + 64 : lo + 80] = [lo + 64 + idx for idx in b_perm]
        if foot_stance_slice is not None:
            lo, _ = foot_stance_slice
            l_src = [lo + 3 + p for p in p_perm]
            r_src = [lo + 7 + p for p in p_perm]
            if mode in (1, 3):
                perm[lo] = lo + 1
                perm[lo + 1] = lo
                perm[lo + 3 : lo + 7] = r_src
                perm[lo + 7 : lo + 11] = l_src
            else:
                perm[lo + 3 : lo + 7] = l_src
                perm[lo + 7 : lo + 11] = r_src
        rows.append(perm)
    return torch.tensor(rows, dtype=torch.long)


def build_cand_k4_perm_table(cand_dim: int) -> torch.Tensor:
    """Build exact ``(4, cand_dim)`` column-permutation lookup for Motif v3 candidates."""
    dim = int(cand_dim)
    rows: list[list[int]] = []
    for mode in constants.MIRROR_MODES:
        perm = list(range(dim))
        if dim >= constants.MOTIF_V3_CAND_DIM:
            p_perm = constants.MIRROR_PANEL_PERMS[mode]
            b_perm = [
                p * constants.N_PANEL_STATES + s
                for p in p_perm
                for s in range(constants.N_PANEL_STATES)
            ]
            perm[22:38] = [22 + idx for idx in b_perm]
            perm[39:55] = [39 + idx for idx in b_perm]
        rows.append(perm)
    return torch.tensor(rows, dtype=torch.long)


class _K4HybridBlock(nn.Module):
    """Causal per-stream GLA/LocalAttn + cross-stream K4-equivariant FFN block."""

    def __init__(
        self,
        stream_dim: int,
        mixer: ChunkedGatedLinearAttention | _LocalCausalAttention,
        *,
        dropout: float = 0.0,
        use_film: bool = True,
        ff_mult: int = 4,
    ) -> None:
        super().__init__()
        self.stream_dim = int(stream_dim)
        self.use_film = bool(use_film)
        self.norm1 = itgpt_tx.ItgptRmsNorm(self.stream_dim)
        self.film1: models._FiLMLayer | None = (
            models._FiLMLayer(self.stream_dim) if self.use_film else None
        )
        self.mixer = mixer
        self.norm2 = itgpt_tx.ItgptRmsNorm(self.stream_dim)
        self.film2: models._FiLMLayer | None = (
            models._FiLMLayer(self.stream_dim) if self.use_film else None
        )
        ff_hidden = max(self.stream_dim, int(ff_mult) * self.stream_dim)
        self.ffn_in = K4EquivariantLinear(self.stream_dim, ff_hidden, bias=False)
        self.ffn_drop1 = nn.Dropout(float(dropout))
        self.ffn_out = K4EquivariantLinear(ff_hidden, self.stream_dim, bias=False)
        self.ffn_drop2 = nn.Dropout(float(dropout))

    def forward(
        self,
        x: torch.Tensor,
        cond: torch.Tensor | None = None,
        *,
        valid_mask: torch.Tensor | None = None,
        inter_tril: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Transform ``(B, L, 4, D_g)`` equivariantly and causally."""
        b, seq_len, n_g, d_g = x.shape
        if seq_len == 0:
            return x
        h_in = (
            self.film1(x, cond) if (self.film1 is not None and cond is not None) else x
        )
        h_flat = self.norm1(h_in).transpose(1, 2).reshape(b * n_g, seq_len, d_g)
        vm_flat = (
            valid_mask.unsqueeze(1).expand(b, n_g, seq_len).reshape(b * n_g, seq_len)
            if valid_mask is not None
            else None
        )
        if isinstance(self.mixer, ChunkedGatedLinearAttention):
            mix_flat = self.mixer(h_flat, valid_mask=vm_flat, inter_tril=inter_tril)
        else:
            mix_flat = self.mixer(h_flat, valid_mask=vm_flat)
        mix = mix_flat.view(b, n_g, seq_len, d_g).transpose(1, 2)
        x = x + mix
        h_ff = (
            self.film2(x, cond) if (self.film2 is not None and cond is not None) else x
        )
        ff_out = self.ffn_drop2(
            self.ffn_out(self.ffn_drop1(nn_func.silu(self.ffn_in(self.norm2(h_ff)))))
        )
        return x + ff_out

    def forward_step(
        self,
        x_step: torch.Tensor,
        cond_step: torch.Tensor | None = None,
        state: Any = None,
        *,
        pos_idx: int | torch.Tensor = 0,
    ) -> tuple[torch.Tensor, Any]:
        """Transform ``(B, 1, 4, D_g)`` equivariantly for one decoding step."""
        b, seq_len, n_g, d_g = x_step.shape
        h_in = (
            self.film1(x_step, cond_step)
            if (self.film1 is not None and cond_step is not None)
            else x_step
        )
        h_flat = self.norm1(h_in).transpose(1, 2).reshape(b * n_g, seq_len, d_g)
        if isinstance(self.mixer, _LocalCausalAttention):
            mix_flat, next_state = self.mixer.forward_step(
                h_flat, state, pos_idx=pos_idx
            )
        else:
            mix_flat, next_state = self.mixer.forward_step(h_flat, state)
        mix = mix_flat.view(b, n_g, seq_len, d_g).transpose(1, 2)
        x = x_step + mix
        h_ff = (
            self.film2(x, cond_step)
            if (self.film2 is not None and cond_step is not None)
            else x
        )
        ff_out = self.ffn_drop2(
            self.ffn_out(self.ffn_drop1(nn_func.silu(self.ffn_in(self.norm2(h_ff)))))
        )
        return x + ff_out, next_state


class _BaseGlaSelectionModel(models._BaseSeqSelectionModel):
    """Shared non-autoregressive audio, BiAudio, Motif v3, and memory plumbing."""

    audio_aux_idx: torch.Tensor
    bag_table: torch.Tensor

    def _init_shared_audio_and_heads(
        self,
        *,
        aux_dim: int,
        audio_feature_type: str,
        context_len: int,
        audio_radius: int,
        d_model: int,
        n_heads: int,
        n_audio_layers: int,
        cnn_hidden: int,
        dropout: float,
        audio_dropout: float,
        use_rvq: bool,
        rvq_num_quantizers: int,
        rvq_codebook_size: int,
        rvq_commitment_weight: float,
        use_small_audio_encoder: bool,
        use_mert_attack_sustain: bool,
        use_abs_pos: bool,
        use_aligned_audio_fusion: bool,
        use_aux_head_skip: bool,
        aux_head_skip_dim: int,
        audio_aux_indices: tuple[int, ...] | None,
        mert_dim: int,
        use_motif_v3_attention: bool,
        use_motif_v3_pointer_copy: bool,
        motif_v3_dim: int,
        motif_v3_cand_dim: int,
        use_biaudio_encoder: bool,
        biaudio_layers: int,
        use_causal_song_memory: bool,
        causal_song_memory_dim: int,
        audio_dim: int,
        fusion_dim: int,
        audio_heads: int,
        head_dim_heads: int,
    ) -> None:
        self.aux_dim = int(aux_dim)
        self.audio_feature_type = str(audio_feature_type)
        self.context_len = int(context_len)
        self.d_model = int(d_model)
        self.n_heads = int(n_heads)
        self.use_abs_pos = bool(use_abs_pos)
        self.use_aligned_audio_fusion = bool(use_aligned_audio_fusion)
        eff_audio_drop = (
            float(audio_dropout) if float(audio_dropout) > 0.0 else float(dropout)
        )

        resolved_audio_aux = (
            tuple(int(i) for i in audio_aux_indices)
            if audio_aux_indices is not None
            else tuple(range(self.aux_dim))
        )
        self._slice_audio_aux = resolved_audio_aux != tuple(range(self.aux_dim))
        self.register_buffer(
            "audio_aux_idx",
            torch.tensor(resolved_audio_aux, dtype=torch.long),
            persistent=False,
        )
        self.register_buffer(
            "bag_table",
            torch.from_numpy(constants.BAG_OF_ARROWS_TABLE.copy()),
            persistent=False,
        )

        self.audio_aux_enc = models._BucketedAuxEncoder(
            len(resolved_audio_aux), audio_dim, float(dropout)
        )

        self.has_audio = self.audio_feature_type != constants.AUDIO_TYPE_NONE
        self.aligned_audio_norm: nn.Module | None = None
        self.aligned_audio_proj: nn.Linear | None = None
        self.aligned_audio_gate: nn.Parameter | None = None
        self.aligned_audio_drop: nn.Dropout | None = None
        if self.has_audio:
            self.audio_encoder: models.ItgptSelectionAudioEncoder | None = (
                models.ItgptSelectionAudioEncoder(
                    audio_feature_type=self.audio_feature_type,
                    d_model=audio_dim,
                    audio_radius=audio_radius,
                    cnn_hidden=cnn_hidden,
                    n_heads=audio_heads,
                    dropout=dropout,
                    audio_dropout=eff_audio_drop,
                    use_rvq=use_rvq,
                    rvq_num_quantizers=rvq_num_quantizers,
                    rvq_codebook_size=rvq_codebook_size,
                    rvq_commitment_weight=rvq_commitment_weight,
                    use_small_audio_encoder=use_small_audio_encoder,
                    use_mert_attack_sustain=use_mert_attack_sustain,
                    mert_dim=mert_dim,
                )
            )
            self.audio_pos: nn.Parameter | None = (
                nn.Parameter(torch.zeros(1, self.context_len, audio_dim))
                if self.use_abs_pos
                else None
            )
            if self.audio_pos is not None:
                nn.init.normal_(self.audio_pos, std=0.02)
            self.audio_drop: nn.Dropout | None = nn.Dropout(eff_audio_drop)
            self.kv_ln: nn.Module | None = nn.LayerNorm(audio_dim)
            self.kv_drop: nn.Dropout | None = nn.Dropout(eff_audio_drop)
            self.audio_layers = nn.ModuleList(
                [
                    models._FiLMTransformerBlock(
                        audio_dim,
                        audio_heads,
                        float(dropout),
                        is_causal=False,
                        use_film=True,
                        max_len=max(2048, self.context_len),
                    )
                    for _ in range(int(n_audio_layers))
                ]
            )
            if self.use_aligned_audio_fusion:
                self.aligned_audio_norm = itgpt_tx.ItgptRmsNorm(audio_dim)
                self.aligned_audio_proj = nn.Linear(audio_dim, fusion_dim)
                self.aligned_audio_gate = nn.Parameter(torch.full((fusion_dim,), 0.2))
                self.aligned_audio_drop = nn.Dropout(eff_audio_drop)
                models._init_module(self.aligned_audio_proj)
        else:
            self.audio_encoder = None
            self.audio_pos = None
            self.audio_drop = None
            self.kv_ln = None
            self.kv_drop = None
            self.audio_layers = nn.ModuleList()

        self.use_aux_head_skip = bool(use_aux_head_skip)
        self.aux_head_skip: nn.Sequential | None = None
        if self.use_aux_head_skip:
            skip_w = int(aux_head_skip_dim)
            skip = nn.Sequential(
                nn.Linear(self.aux_dim, skip_w),
                nn.GELU(),
                nn.Dropout(float(dropout)),
                nn.Linear(skip_w, fusion_dim),
                nn.LayerNorm(fusion_dim),
            )
            for layer in skip:
                models._init_module(layer)
            self.aux_head_skip = skip

        self.use_biaudio_encoder = bool(use_biaudio_encoder)
        self.biaudio_encoder: models.BidirectionalAudioRhythmEncoder | None = None
        self.biaudio_proj: nn.Linear | None = None
        self.biaudio_gate: nn.Parameter | None = None
        self.biaudio_drop: nn.Dropout | None = None
        if self.use_biaudio_encoder:
            self.biaudio_encoder = models.BidirectionalAudioRhythmEncoder(
                audio_aux_dim=len(resolved_audio_aux),
                d_model=audio_dim,
                n_heads=audio_heads,
                n_layers=int(biaudio_layers),
                dropout=float(dropout),
                context_len=self.context_len,
                extra_feat_dim=audio_dim if self.has_audio else 0,
            )
            self.biaudio_proj = nn.Linear(audio_dim, fusion_dim)
            self.biaudio_gate = nn.Parameter(torch.full((fusion_dim,), 0.1))
            self.biaudio_drop = nn.Dropout(eff_audio_drop)
            models._init_module(self.biaudio_proj)

        self.use_motif_v3_attention = bool(use_motif_v3_attention)
        self.use_motif_v3_pointer_copy = bool(use_motif_v3_pointer_copy)
        self.motif_v3_head: models.MotifV3CandidateHead | None = (
            models.MotifV3CandidateHead(
                hidden_dim=fusion_dim,
                cand_dim=int(motif_v3_cand_dim),
                v3_dim=int(motif_v3_dim),
                n_heads=head_dim_heads,
                dropout=float(dropout),
                use_attention=self.use_motif_v3_attention,
                use_pointer_copy=self.use_motif_v3_pointer_copy,
            )
            if (self.use_motif_v3_attention or self.use_motif_v3_pointer_copy)
            else None
        )

        self.use_causal_song_memory = bool(use_causal_song_memory)
        mem_aud_dim = (
            len(resolved_audio_aux)
            + (audio_dim if self.has_audio else 0)
            + (audio_dim if self.use_biaudio_encoder else 0)
        )
        self.causal_song_memory_head: models.FullSongCausalMemoryHead | None = (
            models.FullSongCausalMemoryHead(
                hidden_dim=fusion_dim,
                audio_rhythm_dim=mem_aud_dim,
                mem_dim=int(causal_song_memory_dim),
                n_heads=head_dim_heads,
                dropout=float(dropout),
            )
            if self.use_causal_song_memory
            else None
        )

    @staticmethod
    def _slice_state_entry(entry: Any, active_b: int) -> Any:
        if entry is None:
            return None
        if isinstance(entry, dict):
            if "k" in entry and "v" in entry:
                return {
                    "k": entry["k"][:active_b],
                    "v": entry["v"][:active_b],
                    "step_of_slot": entry["step_of_slot"],
                }
            if "state" in entry:
                return {"state": entry["state"][:active_b]}
            return {
                k: v[:active_b] if isinstance(v, torch.Tensor) else v
                for k, v in entry.items()
            }
        if isinstance(entry, tuple):
            return tuple(t[:active_b] for t in entry)
        return entry[:active_b]

    @staticmethod
    def _normalize_step_inputs(
        prev_token: torch.Tensor,
        aux_step: torch.Tensor,
        step_aux: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        toks = prev_token if prev_token.ndim >= 2 else prev_token.unsqueeze(1)
        toks = toks.to(torch.long).clamp(0, constants.VOCAB_SIZE - 1)
        aux_s = aux_step if aux_step.ndim >= 3 else aux_step.unsqueeze(1)
        if step_aux is None:
            aux_tok = aux_s
        else:
            aux_tok = step_aux if step_aux.ndim >= 3 else step_aux.unsqueeze(1)
        return toks, aux_s, aux_tok

    @staticmethod
    def _step_pos_at(
        step_pos_table: torch.Tensor | None,
        step_idx: int | torch.Tensor,
        dtype: torch.dtype,
    ) -> torch.Tensor | None:
        if step_pos_table is None:
            return None
        max_p = int(step_pos_table.shape[1]) - 1
        if isinstance(step_idx, torch.Tensor):
            idx_t = (
                step_idx.to(device=step_pos_table.device, dtype=torch.long)
                .clamp(0, max_p)
                .view(1)
            )
            return step_pos_table.index_select(1, idx_t).to(dtype)
        idx = min(int(step_idx), max_p)
        return step_pos_table[:, idx : idx + 1, :].to(dtype)

    def _init_base_freerun_cache(
        self,
        aux: torch.Tensor,
        *,
        step_audio: torch.Tensor | None,
        audio_ctx: torch.Tensor | None,
        biaudio_ctx: torch.Tensor | None,
        valid_mask: torch.Tensor | None,
        step_pos: nn.Parameter | None,
        target_dtype: torch.dtype,
        max_steps: int | None = None,
        static_cache: bool = False,
    ) -> dict[str, Any]:
        b, seq_len = int(aux.shape[0]), int(aux.shape[1])
        resolved_audio_ctx, _ = self._resolve_audio_context(
            step_audio,
            aux,
            audio_ctx=audio_ctx,
            valid_mask=valid_mask,
            batch_size=b,
            rdrop_dedup_audio=False,
        )
        aligned_audio_delta = self._project_aligned_audio(
            resolved_audio_ctx, seq_len, target_dtype
        )
        biaudio_delta, b_ctx_mem = self._compute_biaudio_fusion(
            aux,
            audio_ctx=resolved_audio_ctx,
            biaudio_ctx=biaudio_ctx,
            valid_mask=valid_mask,
            seq_len=seq_len,
            target_dtype=target_dtype,
            rdrop_dedup_audio=False,
        )
        step_pos_table = (
            self._slice_pos(step_pos, seq_len) if step_pos is not None else None
        )
        mem_state: Any = None
        if static_cache and self.causal_song_memory_head is not None:
            cap = max(int(max_steps or 0), seq_len, 1)
            mem_state = self.causal_song_memory_head.init_static_state(
                b, cap, device=aux.device, dtype=target_dtype
            )
        return {
            "audio_ctx": resolved_audio_ctx,
            "aligned_audio_delta": aligned_audio_delta,
            "biaudio_delta": biaudio_delta,
            "b_ctx_mem": b_ctx_mem,
            "step_pos": step_pos_table,
            "memory_state": mem_state,
        }

    @classmethod
    def _slice_base_freerun_cache(
        cls, cache: dict[str, Any], active_b: int
    ) -> dict[str, Any]:
        return {
            "audio_ctx": cls._slice_state_entry(cache.get("audio_ctx"), active_b),
            "aligned_audio_delta": cls._slice_state_entry(
                cache.get("aligned_audio_delta"), active_b
            ),
            "biaudio_delta": cls._slice_state_entry(
                cache.get("biaudio_delta"), active_b
            ),
            "b_ctx_mem": cls._slice_state_entry(cache.get("b_ctx_mem"), active_b),
            "step_pos": cache.get("step_pos"),
            "memory_state": models._slice_mem_state(
                cache.get("memory_state"), active_b
            ),
        }

    def _apply_k4_heads_step(
        self,
        h: torch.Tensor,
        toks: torch.Tensor,
        aux_s: torch.Tensor,
        cache: dict[str, Any],
        *,
        step_idx: int | torch.Tensor,
        stream_dim: int,
        cand_k4_perm: torch.Tensor,
        cand_target_k4_perm: torch.Tensor,
        k4_cls_table: torch.Tensor,
        head: nn.Module,
        motif_cand_feats: torch.Tensor | None = None,
        motif_cand_targets: torch.Tensor | None = None,
        motif_cand_valid: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, Any]:
        b = int(h.shape[0])
        copy_delta: torch.Tensor | None = None
        if self.motif_v3_head is not None and motif_cand_feats is not None:
            cf = (
                motif_cand_feats.unsqueeze(1)
                if motif_cand_feats.ndim == 3
                else motif_cand_feats
            )
            ct = (
                motif_cand_targets.unsqueeze(1)
                if (motif_cand_targets is not None and motif_cand_targets.ndim == 3)
                else motif_cand_targets
            )
            cv = (
                motif_cand_valid.unsqueeze(1)
                if (motif_cand_valid is not None and motif_cand_valid.ndim == 2)
                else motif_cand_valid
            )
            k_cap = int(cf.shape[2])
            cand_dim = int(cf.shape[-1])
            cand_perm = cand_k4_perm[:, :cand_dim]
            cf_streams = (
                cf[..., cand_perm]
                .permute(0, 3, 1, 2, 4)
                .reshape(b * 4, 1, k_cap, cand_dim)
            )
            ct_streams = (
                ct[..., cand_target_k4_perm]
                .permute(0, 3, 1, 2, 4)
                .reshape(b * 4, 1, k_cap, 4)
                if ct is not None
                else None
            )
            cv_streams = (
                cv.unsqueeze(1).expand(b, 4, 1, k_cap).reshape(b * 4, 1, k_cap)
                if cv is not None
                else None
            )
            h_flat = h.permute(0, 2, 1, 3).reshape(b * 4, 1, stream_dim)
            h_v3, raw_cd = self.motif_v3_head(
                h_flat, cf_streams, ct_streams, cv_streams
            )
            h = h_v3.view(b, 4, 1, stream_dim).permute(0, 2, 1, 3)
            if self.use_motif_v3_pointer_copy and ct is not None and k_cap > 0:
                cd_4 = raw_cd.view(b, 4, 1, constants.N_ARROW_CLASSES)
                gather_idx = k4_cls_table.view(
                    1, 4, 1, constants.N_ARROW_CLASSES
                ).expand(b, 4, 1, constants.N_ARROW_CLASSES)
                copy_delta = torch.gather(cd_4, dim=-1, index=gather_idx).mean(dim=1)

        next_mem_state = cache.get("memory_state")
        if self.causal_song_memory_head is not None:
            audio_ctx = cache.get("audio_ctx")
            b_ctx_mem = cache.get("b_ctx_mem")
            aud_ctx_step = (
                models._select_step_slice(audio_ctx, step_idx)
                if audio_ctx is not None
                else None
            )
            b_ctx_step = (
                models._select_step_slice(b_ctx_mem, step_idx)
                if b_ctx_mem is not None
                else None
            )
            aud_for_mem = self._build_mem_audio(
                aux_s, audio_ctx=aud_ctx_step, b_ctx_mem=b_ctx_step, seq_len=1
            )
            h_inv = h.mean(dim=-2)
            h_mem, mem_copy_delta, next_mem_state = self.causal_song_memory_head(
                h_inv,
                aud_for_mem,
                toks,
                memory_state=next_mem_state,
                step_idx=step_idx,
            )
            h = h + (h_mem - h_inv).unsqueeze(-2)
            copy_delta = (
                mem_copy_delta if copy_delta is None else (copy_delta + mem_copy_delta)
            )

        logits = head(h).float()
        if copy_delta is not None:
            logits = logits + copy_delta
        return logits, next_mem_state


class GlaHybridSelectionModel(_BaseGlaSelectionModel):
    """2:1 Chunked-GLA + Sliding-Window Causal Hybrid step selection model.

    Matches :class:`stepcovnet.selection.models.ItgptSelectionModel`'s forward
    and encoder contract so it plugs cleanly into training, K4-RDrop, TPU/CUDA
    eval, and ensembling while introducing a genuinely non-Transformer,
    non-LSTM exponential-decay associative memory inductive bias.

    Args:
        aux_dim: Per-step rhythm/side scalar feature dimension.
        audio_feature_type: ``"mel"``, ``"mert"``, or ``"none"``.
        context_len: Maximum step sequence window length.
        audio_radius: Audio frame radius around each step.
        d_model: Main decoder hidden width.
        n_heads: Attention head count.
        n_layers: Total causal hybrid decoder blocks (2:1 GLA to LocalAttn).
        n_audio_layers: Bidirectional audio self-attention layer count.
        window_size: Causal sliding-window size for local attention layers.
        gla_chunk_size: Chunk size for :class:`ChunkedGatedLinearAttention`.
        cnn_hidden: Base CNN width for mel/ITGPTs audio encoder.
        dropout: Decoder and residual dropout probability.
        audio_dropout: Extra dropout for audio encoder paths (``0.0`` inherits
            ``dropout``).
        use_rvq: Enable 4-codebook cosine RVQ in log-mel audio encoder.
        rvq_num_quantizers: Residual codebook count.
        rvq_codebook_size: Entries per RVQ codebook.
        rvq_commitment_weight: RVQ commitment loss weight.
        use_small_audio_encoder: Use ITGPTs small audio encoder.
        use_mert_attack_sustain: Use pre/post attack-sustain mean pool for MERT.
        use_abs_pos: Add learned positional embeddings.
        use_aligned_audio_fusion: Gate step-aligned audio context into decoder.
        use_factored_step_input: Add 17-dim 4-panel bag-of-arrows projection and
            aux FiLM conditioning.
        use_aux_head_skip: Project causal ``step_aux`` residual before output head.
        aux_head_skip_dim: Hidden width for ``aux_head_skip``.
        audio_aux_indices: Non-autoregressive aux indices safe for bidirectional
            audio context layers (excludes causal hold states).
        prophetnet_horizons: Multi-horizon training head count.
        mert_dim: Feature width for MERT embeddings.
        use_motif_v3_attention: Enable Motif v3 multi-candidate cross-attention.
        use_motif_v3_pointer_copy: Enable Motif v3 causal K4 pointer-copy gate.
        motif_v3_dim: Hidden width inside Motif v3 candidate head.
        motif_v3_cand_dim: Per-candidate input feature width for Motif v3.
        use_biaudio_encoder: Enable bidirectional Transformer over non-causal
            audio/rhythm features fused into decoder steps.
        biaudio_layers: Layer count for bidirectional audio-rhythm encoder.
        use_causal_song_memory: Enable full-song causal memory attention + K4
            pointer-copy logit bias.
        causal_song_memory_dim: Hidden width for full-song causal memory head.
        use_k4_equivariant_head: Use :class:`K4EquivariantHead` (orbit-shared
            100-orbit output projection) instead of dense ``Linear(d, 256)``.
    """

    audio_aux_idx: torch.Tensor
    bag_table: torch.Tensor

    def __init__(
        self,
        *,
        aux_dim: int,
        audio_feature_type: str = constants.AUDIO_TYPE_MEL,
        context_len: int = constants.ITGPT_CONTEXT_LEN,
        audio_radius: int = constants.ITGPT_AUDIO_RADIUS,
        d_model: int = 256,
        n_heads: int = 8,
        n_layers: int = 9,
        n_audio_layers: int = 2,
        window_size: int = 32,
        gla_chunk_size: int = 16,
        local_every: int = 3,
        cnn_hidden: int = 32,
        dropout: float = 0.1,
        audio_dropout: float = 0.0,
        use_rvq: bool = True,
        rvq_num_quantizers: int = 4,
        rvq_codebook_size: int = 512,
        rvq_commitment_weight: float = 0.25,
        use_small_audio_encoder: bool = False,
        use_mert_attack_sustain: bool = False,
        use_abs_pos: bool = True,
        use_aligned_audio_fusion: bool = True,
        use_factored_step_input: bool = True,
        use_aux_head_skip: bool = False,
        aux_head_skip_dim: int = 128,
        audio_aux_indices: tuple[int, ...] | None = None,
        prophetnet_horizons: int = constants.ITGPT_PROPHETNET_HORIZONS,
        mert_dim: int = constants.MERT_DIM,
        use_motif_v3_attention: bool = False,
        use_motif_v3_pointer_copy: bool = False,
        motif_v3_dim: int = 64,
        motif_v3_cand_dim: int = constants.MOTIF_V3_CAND_DIM,
        use_biaudio_encoder: bool = False,
        biaudio_layers: int = 2,
        use_causal_song_memory: bool = False,
        causal_song_memory_dim: int = 64,
        use_k4_equivariant_head: bool = False,
    ) -> None:
        super().__init__()
        self.n_layers = max(1, int(n_layers))
        self.local_every = max(1, int(local_every))
        self.prophetnet_horizons = max(1, int(prophetnet_horizons))
        self.use_factored_step_input = bool(use_factored_step_input)
        self.use_k4_equivariant_head = bool(use_k4_equivariant_head)
        self._init_shared_audio_and_heads(
            aux_dim=aux_dim,
            audio_feature_type=audio_feature_type,
            context_len=context_len,
            audio_radius=audio_radius,
            d_model=d_model,
            n_heads=n_heads,
            n_audio_layers=n_audio_layers,
            cnn_hidden=cnn_hidden,
            dropout=dropout,
            audio_dropout=audio_dropout,
            use_rvq=use_rvq,
            rvq_num_quantizers=rvq_num_quantizers,
            rvq_codebook_size=rvq_codebook_size,
            rvq_commitment_weight=rvq_commitment_weight,
            use_small_audio_encoder=use_small_audio_encoder,
            use_mert_attack_sustain=use_mert_attack_sustain,
            use_abs_pos=use_abs_pos,
            use_aligned_audio_fusion=use_aligned_audio_fusion,
            use_aux_head_skip=use_aux_head_skip,
            aux_head_skip_dim=aux_head_skip_dim,
            audio_aux_indices=audio_aux_indices,
            mert_dim=mert_dim,
            use_motif_v3_attention=use_motif_v3_attention,
            use_motif_v3_pointer_copy=use_motif_v3_pointer_copy,
            motif_v3_dim=motif_v3_dim,
            motif_v3_cand_dim=motif_v3_cand_dim,
            use_biaudio_encoder=use_biaudio_encoder,
            biaudio_layers=biaudio_layers,
            use_causal_song_memory=use_causal_song_memory,
            causal_song_memory_dim=causal_song_memory_dim,
            audio_dim=int(d_model),
            fusion_dim=int(d_model),
            audio_heads=int(n_heads),
            head_dim_heads=int(n_heads),
        )

        self.step_emb = nn.Embedding(constants.VOCAB_SIZE, self.d_model)
        self.bag_proj: nn.Linear | None = (
            nn.Linear(constants.BAG_OF_ARROWS_DIM, self.d_model)
            if self.use_factored_step_input
            else None
        )
        if self.bag_proj is not None:
            models._init_module(self.bag_proj)
        self.step_pos: nn.Parameter | None = (
            nn.Parameter(torch.zeros(1, self.context_len, self.d_model))
            if self.use_abs_pos
            else None
        )
        if self.step_pos is not None:
            nn.init.normal_(self.step_pos, std=0.02)
        self.tok_ln = itgpt_tx.ItgptRmsNorm(self.d_model)
        self.tok_drop = nn.Dropout(float(dropout))
        self.step_aux_enc = models._BucketedAuxEncoder(
            self.aux_dim, self.d_model, float(dropout)
        )

        # 2:1 GLA : LocalCausalAttention causal sequence blocks.
        self.layers = nn.ModuleList(
            [
                (
                    LocalCausalAttentionBlock(
                        self.d_model,
                        self.n_heads,
                        window_size=window_size,
                        dropout=float(dropout),
                        use_film=self.use_factored_step_input,
                    )
                    if (li % self.local_every == self.local_every - 1)
                    else _CausalHybridBlock(
                        self.d_model,
                        ChunkedGatedLinearAttention(
                            self.d_model,
                            self.n_heads,
                            chunk_size=gla_chunk_size,
                            dropout=float(dropout),
                        ),
                        dropout=float(dropout),
                        use_film=self.use_factored_step_input,
                    )
                )
                for li in range(self.n_layers)
            ]
        )

        self.final_norm = itgpt_tx.ItgptRmsNorm(self.d_model)

        if self.use_k4_equivariant_head:
            stream_dim = max(8, self.d_model // 4)
            in_proj_dim = None if (4 * stream_dim == self.d_model) else self.d_model
            self.heads = nn.ModuleList(
                [
                    K4EquivariantHead(stream_dim, in_dim=in_proj_dim)
                    for _ in range(self.prophetnet_horizons)
                ]
            )
        else:
            self.heads = nn.ModuleList(
                [
                    nn.Linear(self.d_model, constants.N_ARROW_CLASSES)
                    for _ in range(self.prophetnet_horizons)
                ]
            )
            for head in self.heads:
                models._init_module(head)

    def _run_seq_layers(
        self,
        h: torch.Tensor,
        *,
        seq_len: int,
        step_aux_emb: torch.Tensor,
        aux: torch.Tensor,
        audio_ctx: torch.Tensor | None,
        biaudio_ctx: torch.Tensor | None,
        valid_mask: torch.Tensor | None,
        audio_valid_mask: torch.Tensor | None,
        rdrop_dedup_audio: bool,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Run GLA+LocalAttn causal layers and BiAudio fusion over ``h``."""
        _ = audio_valid_mask
        audio_delta = self._project_aligned_audio(audio_ctx, seq_len, h.dtype)
        if audio_delta is not None:
            h = h + audio_delta

        aux_cond = step_aux_emb.to(h.dtype) if self.use_factored_step_input else None
        shared_inter_tril: torch.Tensor | None = None
        if seq_len > 0:
            gla_chunks = [
                block.mixer.chunk_size
                for block in self.layers
                if isinstance(block.mixer, ChunkedGatedLinearAttention)
            ]
            if gla_chunks:
                c = gla_chunks[0]
                n_chunks = (seq_len + c - 1) // c
                shared_inter_tril = torch.tril(
                    torch.ones((n_chunks, n_chunks), device=h.device, dtype=torch.bool),
                    diagonal=-1,
                )
        for block in self.layers:
            if (
                shared_inter_tril is not None
                and isinstance(block.mixer, ChunkedGatedLinearAttention)
                and block.mixer.chunk_size == gla_chunks[0]
            ):
                h = block(
                    h, aux_cond, valid_mask=valid_mask, inter_tril=shared_inter_tril
                )
            else:
                h = block(h, aux_cond, valid_mask=valid_mask)

        bi_delta, b_ctx_mem = self._compute_biaudio_fusion(
            aux,
            audio_ctx=audio_ctx,
            biaudio_ctx=biaudio_ctx,
            valid_mask=valid_mask,
            seq_len=seq_len,
            target_dtype=h.dtype,
            rdrop_dedup_audio=rdrop_dedup_audio,
        )
        if bi_delta is not None:
            h = h + bi_delta
        return h, b_ctx_mem

    def init_freerun_cache(
        self,
        aux: torch.Tensor,
        *,
        step_audio: torch.Tensor | None = None,
        audio_ctx: torch.Tensor | None = None,
        biaudio_ctx: torch.Tensor | None = None,
        valid_mask: torch.Tensor | None = None,
        audio_valid_mask: torch.Tensor | None = None,
        max_cache_len: int | None = None,
    ) -> dict[str, Any]:
        """Precompute non-autoregressive encoders and allocate empty recurrent states."""
        _ = audio_valid_mask, max_cache_len
        cache = self._init_base_freerun_cache(
            aux,
            step_audio=step_audio,
            audio_ctx=audio_ctx,
            biaudio_ctx=biaudio_ctx,
            valid_mask=valid_mask,
            step_pos=self.step_pos,
            target_dtype=self.step_emb.weight.dtype,
        )
        cache["layer_states"] = [None] * len(self.layers)
        return cache

    def slice_freerun_cache(
        self, cache: dict[str, Any], active_b: int
    ) -> dict[str, Any]:
        """Slice cached decoder and precomputed audio tensors to ``active_b``."""
        sliced = self._slice_base_freerun_cache(cache, active_b)
        sliced["layer_states"] = [
            self._slice_state_entry(s, active_b) for s in cache["layer_states"]
        ]
        return sliced

    def forward_step(
        self,
        prev_token: torch.Tensor,
        aux_step: torch.Tensor,
        cache: dict[str, Any],
        *,
        step_idx: int,
        step_aux: torch.Tensor | None = None,
        motif_cand_feats: torch.Tensor | None = None,
        motif_cand_targets: torch.Tensor | None = None,
        motif_cand_valid: torch.Tensor | None = None,
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        """Run one exact ``O(1)``/sliding-window incremental decoding step."""
        toks, aux_s, aux_tok = self._normalize_step_inputs(
            prev_token, aux_step, step_aux
        )
        step_aux_emb = self.step_aux_enc(aux_tok)
        tok_emb = self.step_emb(toks)
        if self.bag_proj is not None:
            bag_feat = nn_func.embedding(toks, self.bag_table).to(tok_emb.dtype)
            tok_emb = tok_emb + self.bag_proj(bag_feat)
        h = tok_emb
        pos_step = self._step_pos_at(cache.get("step_pos"), step_idx, tok_emb.dtype)
        if pos_step is not None:
            h = h + pos_step
        h = self.tok_drop(self.tok_ln(h))

        aligned_audio_delta = cache.get("aligned_audio_delta")
        if aligned_audio_delta is not None:
            h = h + aligned_audio_delta[:, step_idx : step_idx + 1, :].to(h.dtype)

        aux_cond = step_aux_emb.to(h.dtype) if self.use_factored_step_input else None
        next_layer_states: list[Any] = []
        for block, state in zip(self.layers, cache["layer_states"], strict=True):
            h, next_state = cast(Any, block).forward_step(h, aux_cond, state)
            next_layer_states.append(next_state)

        biaudio_delta = cache.get("biaudio_delta")
        if biaudio_delta is not None:
            h = h + biaudio_delta[:, step_idx : step_idx + 1, :].to(h.dtype)

        h = self.final_norm(h)
        if self.aux_head_skip is not None:
            h = h + self.aux_head_skip(aux_tok.to(h.dtype))

        copy_delta: torch.Tensor | None = None
        if self.motif_v3_head is not None and motif_cand_feats is not None:
            cf = (
                motif_cand_feats.unsqueeze(1)
                if motif_cand_feats.ndim == 3
                else motif_cand_feats
            )
            ct = (
                motif_cand_targets.unsqueeze(1)
                if (motif_cand_targets is not None and motif_cand_targets.ndim == 3)
                else motif_cand_targets
            )
            cv = (
                motif_cand_valid.unsqueeze(1)
                if (motif_cand_valid is not None and motif_cand_valid.ndim == 2)
                else motif_cand_valid
            )
            h, copy_delta = self.motif_v3_head(h, cf, ct, cv)

        next_mem_state = cache.get("memory_state")
        if self.causal_song_memory_head is not None:
            audio_ctx = cache.get("audio_ctx")
            b_ctx_mem = cache.get("b_ctx_mem")
            aud_ctx_step = (
                audio_ctx[:, step_idx : step_idx + 1, :]
                if audio_ctx is not None
                else None
            )
            b_ctx_step = (
                b_ctx_mem[:, step_idx : step_idx + 1, :]
                if b_ctx_mem is not None
                else None
            )
            aud_for_mem = self._build_mem_audio(
                aux_s, audio_ctx=aud_ctx_step, b_ctx_mem=b_ctx_step, seq_len=1
            )
            h, mem_copy_delta, next_mem_state = self.causal_song_memory_head(
                h, aud_for_mem, toks, memory_state=next_mem_state
            )
            copy_delta = (
                mem_copy_delta if copy_delta is None else (copy_delta + mem_copy_delta)
            )

        logits = self.heads[0](h).float()
        if copy_delta is not None:
            logits = logits + copy_delta
        next_cache = {
            **cache,
            "layer_states": next_layer_states,
            "memory_state": next_mem_state,
        }
        return {"logits": logits}, next_cache


class K4StreamGlaSelectionModel(_BaseGlaSelectionModel):
    """Exact Klein-4 regular-representation 4-stream GLA + LocalAttn hybrid.

    Processes all four Klein-4 symmetry orientations ``(identity, L<->R, D<->U,
    180-deg)`` simultaneously as tensor shape ``(B, L, 4, D_g)`` (where
    ``D_g = d_model // 4``), keeping audio/BiAudio encoders at compact
    ``d_audio = min(256, d_model)`` capacity while mixing cross-stream features
    via :class:`K4EquivariantLinear` FFNs and :class:`K4EquivariantHead`.
    """

    k4_cls_table: torch.Tensor
    k4_tok_table: torch.Tensor
    aux_k4_perm: torch.Tensor
    cand_k4_perm: torch.Tensor
    cand_target_k4_perm: torch.Tensor

    def __init__(
        self,
        *,
        aux_dim: int,
        audio_feature_type: str = constants.AUDIO_TYPE_MEL,
        context_len: int = constants.ITGPT_CONTEXT_LEN,
        audio_radius: int = constants.ITGPT_AUDIO_RADIUS,
        d_model: int = 320,
        n_heads: int = 8,
        stream_heads: int = 4,
        n_layers: int = 9,
        n_audio_layers: int = 2,
        window_size: int = 32,
        gla_chunk_size: int = 16,
        local_every: int = 3,
        ff_mult: int = 4,
        cnn_hidden: int = 32,
        dropout: float = 0.1,
        audio_dropout: float = 0.0,
        use_rvq: bool = True,
        rvq_num_quantizers: int = 4,
        rvq_codebook_size: int = 512,
        rvq_commitment_weight: float = 0.25,
        use_small_audio_encoder: bool = False,
        use_mert_attack_sustain: bool = False,
        use_abs_pos: bool = True,
        use_aligned_audio_fusion: bool = True,
        use_factored_step_input: bool = True,
        use_aux_head_skip: bool = False,
        aux_head_skip_dim: int = 128,
        audio_aux_indices: tuple[int, ...] | None = None,
        hold_state_slice: tuple[int, int] | None = None,
        panel_recency_slice: tuple[int, int] | None = None,
        motif_slice: tuple[int, int] | None = None,
        foot_stance_slice: tuple[int, int] | None = None,
        prophetnet_horizons: int = 1,
        mert_dim: int = constants.MERT_DIM,
        use_motif_v3_attention: bool = False,
        use_motif_v3_pointer_copy: bool = False,
        motif_v3_dim: int = 64,
        motif_v3_cand_dim: int = constants.MOTIF_V3_CAND_DIM,
        use_biaudio_encoder: bool = False,
        biaudio_layers: int = 2,
        use_causal_song_memory: bool = False,
        causal_song_memory_dim: int = 64,
        k4_gla_cross_every: int = 0,
    ) -> None:
        super().__init__()
        d_model_i = int(d_model)
        if d_model_i < 16 or d_model_i % 4 != 0:
            raise ValueError(
                f"d_model must be >= 16 and divisible by 4 for k4_gla, got {d_model}"
            )
        self.stream_dim = d_model_i // 4
        self.stream_heads = _resolve_divisor_heads(stream_heads, self.stream_dim)
        self.d_audio = 256 if d_model_i >= 256 else d_model_i
        self.audio_heads = _resolve_divisor_heads(n_heads, self.d_audio)
        self.n_layers = max(1, int(n_layers))
        self.local_every = max(1, int(local_every))
        self.k4_gla_cross_every = max(0, int(k4_gla_cross_every))
        self.prophetnet_horizons = max(1, int(prophetnet_horizons))
        self.use_factored_step_input = bool(use_factored_step_input)
        self.use_k4_equivariant_head = True

        self._init_shared_audio_and_heads(
            aux_dim=aux_dim,
            audio_feature_type=audio_feature_type,
            context_len=context_len,
            audio_radius=audio_radius,
            d_model=d_model_i,
            n_heads=n_heads,
            n_audio_layers=n_audio_layers,
            cnn_hidden=cnn_hidden,
            dropout=dropout,
            audio_dropout=audio_dropout,
            use_rvq=use_rvq,
            rvq_num_quantizers=rvq_num_quantizers,
            rvq_codebook_size=rvq_codebook_size,
            rvq_commitment_weight=rvq_commitment_weight,
            use_small_audio_encoder=use_small_audio_encoder,
            use_mert_attack_sustain=use_mert_attack_sustain,
            use_abs_pos=use_abs_pos,
            use_aligned_audio_fusion=use_aligned_audio_fusion,
            use_aux_head_skip=use_aux_head_skip,
            aux_head_skip_dim=aux_head_skip_dim,
            audio_aux_indices=audio_aux_indices,
            mert_dim=mert_dim,
            use_motif_v3_attention=use_motif_v3_attention,
            use_motif_v3_pointer_copy=use_motif_v3_pointer_copy,
            motif_v3_dim=motif_v3_dim,
            motif_v3_cand_dim=motif_v3_cand_dim,
            use_biaudio_encoder=use_biaudio_encoder,
            biaudio_layers=biaudio_layers,
            use_causal_song_memory=use_causal_song_memory,
            causal_song_memory_dim=causal_song_memory_dim,
            audio_dim=self.d_audio,
            fusion_dim=self.stream_dim,
            audio_heads=self.audio_heads,
            head_dim_heads=self.stream_heads,
        )

        self.register_buffer(
            "k4_cls_table",
            torch.tensor(
                [list(constants.MIRROR_TABLES[m]) for m in constants.MIRROR_MODES],
                dtype=torch.long,
            ),
            persistent=False,
        )
        self.register_buffer(
            "k4_tok_table",
            torch.tensor(
                [
                    [
                        *constants.MIRROR_TABLES[m],
                        constants.START_TOKEN_ID,
                        constants.BLANK_TOKEN_ID,
                    ]
                    for m in constants.MIRROR_MODES
                ],
                dtype=torch.long,
            ),
            persistent=False,
        )
        self.register_buffer(
            "aux_k4_perm",
            build_aux_k4_perm_table(
                self.aux_dim,
                hold_state_slice=hold_state_slice,
                panel_recency_slice=panel_recency_slice,
                motif_slice=motif_slice,
                foot_stance_slice=foot_stance_slice,
            ),
            persistent=False,
        )
        self.register_buffer(
            "cand_k4_perm",
            build_cand_k4_perm_table(int(motif_v3_cand_dim)),
            persistent=False,
        )
        self.register_buffer(
            "cand_target_k4_perm",
            torch.tensor(
                [[k ^ m for k in range(4)] for m in constants.MIRROR_MODES],
                dtype=torch.long,
            ),
            persistent=False,
        )

        self.step_emb = nn.Embedding(constants.VOCAB_SIZE, self.stream_dim)
        self.bag_proj: nn.Linear | None = (
            nn.Linear(constants.BAG_OF_ARROWS_DIM, self.stream_dim)
            if self.use_factored_step_input
            else None
        )
        if self.bag_proj is not None:
            models._init_module(self.bag_proj)
        self.step_pos: nn.Parameter | None = (
            nn.Parameter(torch.zeros(1, self.context_len, self.stream_dim))
            if self.use_abs_pos
            else None
        )
        if self.step_pos is not None:
            nn.init.normal_(self.step_pos, std=0.02)
        self.tok_ln = itgpt_tx.ItgptRmsNorm(self.stream_dim)
        self.tok_drop = nn.Dropout(float(dropout))
        self.step_aux_enc = models._BucketedAuxEncoder(
            self.aux_dim, self.stream_dim, float(dropout)
        )

        self.layers = nn.ModuleList(
            [
                _K4HybridBlock(
                    self.stream_dim,
                    (
                        _LocalCausalAttention(
                            self.stream_dim,
                            self.stream_heads,
                            window_size=window_size,
                            dropout=float(dropout),
                        )
                        if (li % self.local_every == self.local_every - 1)
                        else ChunkedGatedLinearAttention(
                            self.stream_dim,
                            self.stream_heads,
                            chunk_size=gla_chunk_size,
                            dropout=float(dropout),
                        )
                    ),
                    dropout=float(dropout),
                    use_film=self.use_factored_step_input,
                    ff_mult=int(ff_mult),
                )
                for li in range(self.n_layers)
            ]
        )
        self.cross_audio_proj: nn.Linear | None = None
        self.cross_layers = nn.ModuleList()
        self._layer_to_cross_idx: dict[int, int] = {}
        if self.has_audio and self.k4_gla_cross_every > 0:
            cross_indices = [
                li
                for li in range(self.n_layers)
                if (li + 1) % self.k4_gla_cross_every == 0
            ]
            if cross_indices:
                from stepcovnet.selection.k4_itgpt_model import (  # noqa: PLC0415
                    _K4ItgptCrossBlock,
                )

                self.cross_audio_proj = nn.Linear(self.d_audio, self.stream_dim)
                models._init_module(self.cross_audio_proj)
                max_rel = max(2048, self.context_len)
                self.cross_layers = nn.ModuleList(
                    [
                        _K4ItgptCrossBlock(
                            self.stream_dim,
                            self.stream_heads,
                            dropout=float(dropout),
                            use_rel_pos_bias=self.use_aligned_audio_fusion,
                            max_len=max_rel,
                            ff_mult=int(ff_mult),
                        )
                        for _ in cross_indices
                    ]
                )
                self._layer_to_cross_idx = {
                    li: idx for idx, li in enumerate(cross_indices)
                }
        self.final_norm = itgpt_tx.ItgptRmsNorm(self.stream_dim)
        self.heads = nn.ModuleList(
            [
                K4EquivariantHead(self.stream_dim)
                for _ in range(self.prophetnet_horizons)
            ]
        )

    def forward(
        self,
        prev_tokens: torch.Tensor,
        aux: torch.Tensor,
        *,
        step_aux: torch.Tensor | None = None,
        step_audio: torch.Tensor | None = None,
        audio_ctx: torch.Tensor | None = None,
        biaudio_ctx: torch.Tensor | None = None,
        valid_mask: torch.Tensor | None = None,
        audio_valid_mask: torch.Tensor | None = None,
        return_future: bool = True,
        tok_drop_p: float = 0.0,
        motif_cand_feats: torch.Tensor | None = None,
        motif_cand_targets: torch.Tensor | None = None,
        motif_cand_valid: torch.Tensor | None = None,
        rdrop_dedup_audio: bool = False,
    ) -> dict[str, Any]:
        """Run exact K4-equivariant 4-stream GLA+LocalAttn decoder over ``(B, L)``."""
        b, seq_len = int(prev_tokens.shape[0]), int(prev_tokens.shape[1])
        audio_ctx, vq_loss = self._resolve_audio_context(
            step_audio,
            aux,
            audio_ctx=audio_ctx,
            valid_mask=valid_mask,
            batch_size=b,
            rdrop_dedup_audio=rdrop_dedup_audio,
        )

        toks = prev_tokens.to(torch.long).clamp(0, constants.VOCAB_SIZE - 1)
        aux_tok = aux if step_aux is None else step_aux
        toks, aux_tok = self._apply_tok_drop(toks, aux_tok, tok_drop_p)

        toks_streams = self.k4_tok_table[:, toks].permute(1, 2, 0)  # (B, L, 4)
        aux_streams = aux_tok[:, :, self.aux_k4_perm]  # (B, L, 4, aux_dim)

        step_aux_emb = self.step_aux_enc(aux_streams)
        tok_emb = self.step_emb(toks_streams)
        if self.bag_proj is not None:
            bag_feat = nn_func.embedding(toks_streams, self.bag_table).to(tok_emb.dtype)
            tok_emb = tok_emb + self.bag_proj(bag_feat)
        h = tok_emb
        if self.step_pos is not None:
            h = h + self._slice_pos(self.step_pos, seq_len).unsqueeze(2).to(
                tok_emb.dtype
            )
        h = self.tok_drop(self.tok_ln(h))

        audio_delta = self._project_aligned_audio(audio_ctx, seq_len, h.dtype)
        if audio_delta is not None:
            h = h + audio_delta.unsqueeze(-2)

        audio_kv: torch.Tensor | None = None
        mem_mask: torch.Tensor | None = None
        shared_rel_buckets: torch.Tensor | None = None
        if (
            self.cross_audio_proj is not None
            and audio_ctx is not None
            and len(self.cross_layers) > 0
        ):
            if rdrop_dedup_audio and b > 1 and b % 2 == 0:
                half = b // 2
                audio_kv_half = self.cross_audio_proj(audio_ctx[:half].to(h.dtype))
                audio_kv_t = torch.cat((audio_kv_half, audio_kv_half), dim=0)
            else:
                audio_kv_t = self.cross_audio_proj(audio_ctx.to(h.dtype))
            audio_kv = audio_kv_t
            if audio_valid_mask is not None:
                mem_mask = audio_valid_mask[:, None, None, :].to(torch.bool)
            elif valid_mask is not None:
                mem_mask = valid_mask[:, None, None, :].to(torch.bool)

            kv_len = int(audio_kv_t.shape[1])
            first_cross = self.cross_layers[0]
            if (
                getattr(first_cross, "rel_pos_bias", None) is not None
                and seq_len > 0
                and kv_len > 0
            ):
                q_pos = torch.arange(seq_len, device=h.device)
                k_pos = torch.arange(kv_len, device=h.device)
                shared_rel_buckets = models._t5_relative_position_bucket(
                    k_pos[None, :] - q_pos[:, None],
                    num_buckets=int(first_cross.num_buckets),  # type: ignore[arg-type]
                    max_distance=int(first_cross.max_distance),  # type: ignore[arg-type]
                )

        shared_inter_tril: torch.Tensor | None = None
        gla_chunk_ref: int | None = None
        if seq_len > 0:
            for block in self.layers:
                if isinstance(block.mixer, ChunkedGatedLinearAttention):
                    gla_chunk_ref = block.mixer.chunk_size
                    n_chunks = (seq_len + gla_chunk_ref - 1) // gla_chunk_ref
                    shared_inter_tril = torch.tril(
                        torch.ones(
                            (n_chunks, n_chunks), device=h.device, dtype=torch.bool
                        ),
                        diagonal=-1,
                    )
                    break

        aux_cond = step_aux_emb.to(h.dtype) if self.use_factored_step_input else None
        for li, block in enumerate(self.layers):
            if (
                shared_inter_tril is not None
                and isinstance(block.mixer, ChunkedGatedLinearAttention)
                and block.mixer.chunk_size == gla_chunk_ref
            ):
                h = block(
                    h, aux_cond, valid_mask=valid_mask, inter_tril=shared_inter_tril
                )
            else:
                h = block(h, aux_cond, valid_mask=valid_mask)
            cross_idx = self._layer_to_cross_idx.get(li)
            if cross_idx is not None and audio_kv is not None:
                h = self.cross_layers[cross_idx](
                    h,
                    audio_kv,
                    memory_mask=mem_mask,
                    rdrop_dedup_audio=rdrop_dedup_audio,
                    rel_buckets=shared_rel_buckets,
                )

        bi_delta, b_ctx_mem = self._compute_biaudio_fusion(
            aux,
            audio_ctx=audio_ctx,
            biaudio_ctx=biaudio_ctx,
            valid_mask=valid_mask,
            seq_len=seq_len,
            target_dtype=h.dtype,
            rdrop_dedup_audio=rdrop_dedup_audio,
        )
        if bi_delta is not None:
            h = h + bi_delta.unsqueeze(-2)

        h = self.final_norm(h)
        if self.aux_head_skip is not None:
            h = h + self.aux_head_skip(aux_streams.to(h.dtype))

        future_logits = (
            [head(h).float() for head in self.heads[1:]]
            if return_future and len(self.heads) > 1
            else []
        )

        copy_delta: torch.Tensor | None = None
        if self.motif_v3_head is not None and motif_cand_feats is not None:
            k_cap = int(motif_cand_feats.shape[2])
            cand_dim = int(motif_cand_feats.shape[-1])
            cand_perm = self.cand_k4_perm[:, :cand_dim]
            cf_streams = (
                motif_cand_feats[..., cand_perm]
                .permute(0, 3, 1, 2, 4)
                .reshape(b * 4, seq_len, k_cap, cand_dim)
            )
            ct_streams = (
                motif_cand_targets[..., self.cand_target_k4_perm]
                .permute(0, 3, 1, 2, 4)
                .reshape(b * 4, seq_len, k_cap, 4)
                if motif_cand_targets is not None
                else None
            )
            cv_streams = (
                motif_cand_valid.unsqueeze(1)
                .expand(b, 4, seq_len, k_cap)
                .reshape(b * 4, seq_len, k_cap)
                if motif_cand_valid is not None
                else None
            )
            h_flat = h.permute(0, 2, 1, 3).reshape(b * 4, seq_len, self.stream_dim)
            h_v3, raw_cd = self.motif_v3_head(
                h_flat, cf_streams, ct_streams, cv_streams
            )
            h = h_v3.view(b, 4, seq_len, self.stream_dim).permute(0, 2, 1, 3)
            if (
                self.use_motif_v3_pointer_copy
                and motif_cand_targets is not None
                and k_cap > 0
            ):
                cd_4 = raw_cd.view(b, 4, seq_len, constants.N_ARROW_CLASSES)
                gather_idx = self.k4_cls_table.view(
                    1, 4, 1, constants.N_ARROW_CLASSES
                ).expand(b, 4, seq_len, constants.N_ARROW_CLASSES)
                copy_delta = torch.gather(cd_4, dim=-1, index=gather_idx).mean(dim=1)

        if self.causal_song_memory_head is not None:
            aud_for_mem = self._build_mem_audio(
                aux, audio_ctx=audio_ctx, b_ctx_mem=b_ctx_mem, seq_len=seq_len
            )
            h_inv = h.mean(dim=-2)
            h_mem, mem_copy_delta, _ = self.causal_song_memory_head(
                h_inv, aud_for_mem, toks, valid_mask=valid_mask
            )
            h = h + (h_mem - h_inv).unsqueeze(-2)
            copy_delta = (
                mem_copy_delta if copy_delta is None else (copy_delta + mem_copy_delta)
            )

        logits = self.heads[0](h).float()
        if copy_delta is not None:
            logits = logits + copy_delta
        return {
            "logits": logits,
            "future_logits": future_logits,
            "vq_loss": vq_loss,
        }

    def init_freerun_cache(
        self,
        aux: torch.Tensor,
        *,
        step_audio: torch.Tensor | None = None,
        audio_ctx: torch.Tensor | None = None,
        biaudio_ctx: torch.Tensor | None = None,
        valid_mask: torch.Tensor | None = None,
        audio_valid_mask: torch.Tensor | None = None,
        max_cache_len: int | None = None,
        max_steps: int | None = None,
        static_cache: bool = False,
        dtype: torch.dtype | None = None,
    ) -> dict[str, Any]:
        """Precompute encoders, cross-attention KVs, and zeroed K4 recurrent state."""
        _ = max_cache_len
        target_dtype = dtype or self.step_emb.weight.dtype
        cache = self._init_base_freerun_cache(
            aux,
            step_audio=step_audio,
            audio_ctx=audio_ctx,
            biaudio_ctx=biaudio_ctx,
            valid_mask=valid_mask,
            step_pos=self.step_pos,
            target_dtype=target_dtype,
            max_steps=max_steps,
            static_cache=static_cache,
        )
        cross_kv: list[tuple[torch.Tensor, torch.Tensor]] = []
        cross_rel_tables: list[tuple[torch.Tensor, torch.Tensor, int] | None] = []
        mem_mask_streams: torch.Tensor | None = None
        resolved_audio_ctx = cache["audio_ctx"]
        if (
            self.cross_audio_proj is not None
            and resolved_audio_ctx is not None
            and len(self.cross_layers) > 0
        ):
            audio_kv = self.cross_audio_proj(resolved_audio_ctx.to(target_dtype))
            mem_mask: torch.Tensor | None = None
            if audio_valid_mask is not None:
                mem_mask = audio_valid_mask[:, None, None, :].to(torch.bool)
            elif valid_mask is not None:
                mem_mask = valid_mask[:, None, None, :].to(torch.bool)
            mem_mask_streams = mem_mask
            cross_kv = [
                cast(Any, cross).precompute_kv(audio_kv) for cross in self.cross_layers
            ]
            kv_len = int(resolved_audio_ctx.shape[1])
            q_max = max(int(max_steps or 0), int(aux.shape[1]), kv_len, 1)
            cross_rel_tables = [
                cast(Any, cross).precompute_rel_bias_table(
                    q_max,
                    kv_len,
                    device=audio_kv.device,
                    dtype=target_dtype,
                )
                for cross in self.cross_layers
            ]
        b = int(aux.shape[0])
        if static_cache:
            layer_states: list[Any] = []
            for blk in self.layers:
                mixer = cast(Any, blk).mixer
                if isinstance(mixer, ChunkedGatedLinearAttention):
                    layer_states.append(
                        mixer.init_static_state(b * 4, device=aux.device)
                    )
                else:
                    layer_states.append(
                        mixer.init_static_kv(
                            b * 4, device=aux.device, dtype=target_dtype
                        )
                    )
            cache["layer_states"] = layer_states
        else:
            cache["layer_states"] = [None] * len(self.layers)
        cache["cross_kv"] = cross_kv
        cache["cross_rel_tables"] = cross_rel_tables
        cache["cross_kv_shared"] = True
        cache["mem_mask_streams"] = mem_mask_streams
        cache["static_cache"] = bool(static_cache)
        return cache

    def slice_freerun_cache(
        self, cache: dict[str, Any], active_b: int
    ) -> dict[str, Any]:
        """Slice K4 decoder, cross-attention KVs, and audio caches to ``active_b``."""
        active_streams = int(active_b) * 4
        cross_rows = (
            int(active_b) if cache.get("cross_kv_shared", False) else active_streams
        )
        sliced = self._slice_base_freerun_cache(cache, active_b)
        sliced["layer_states"] = [
            self._slice_state_entry(s, active_streams) for s in cache["layer_states"]
        ]
        sliced["cross_kv"] = [
            (k[:cross_rows], v[:cross_rows]) for k, v in cache["cross_kv"]
        ]
        sliced["cross_rel_tables"] = cache.get("cross_rel_tables", [])
        sliced["cross_kv_shared"] = cache.get("cross_kv_shared", False)
        sliced["mem_mask_streams"] = self._slice_state_entry(
            cache.get("mem_mask_streams"), cross_rows
        )
        sliced["static_cache"] = cache.get("static_cache", False)
        return sliced

    def forward_step(
        self,
        prev_token: torch.Tensor,
        aux_step: torch.Tensor,
        cache: dict[str, Any],
        *,
        step_idx: int | torch.Tensor,
        step_aux: torch.Tensor | None = None,
        motif_cand_feats: torch.Tensor | None = None,
        motif_cand_targets: torch.Tensor | None = None,
        motif_cand_valid: torch.Tensor | None = None,
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        """Run one exact K4-equivariant incremental decoding step."""
        toks, aux_s, aux_tok = self._normalize_step_inputs(
            prev_token, aux_step, step_aux
        )
        toks_streams = self.k4_tok_table[:, toks].permute(1, 2, 0)  # (B, 1, 4)
        aux_streams = aux_tok[:, :, self.aux_k4_perm]  # (B, 1, 4, aux_dim)

        step_aux_emb = self.step_aux_enc(aux_streams)
        tok_emb = self.step_emb(toks_streams)
        if self.bag_proj is not None:
            bag_feat = nn_func.embedding(toks_streams, self.bag_table).to(tok_emb.dtype)
            tok_emb = tok_emb + self.bag_proj(bag_feat)
        h = tok_emb
        pos_step = self._step_pos_at(cache.get("step_pos"), step_idx, tok_emb.dtype)
        if pos_step is not None:
            h = h + pos_step.unsqueeze(2)
        h = self.tok_drop(self.tok_ln(h))

        aligned_audio_delta = cache.get("aligned_audio_delta")
        if aligned_audio_delta is not None:
            delta_t = models._select_step_slice(aligned_audio_delta, step_idx)
            h = h + delta_t.to(h.dtype).unsqueeze(-2)

        aux_cond = step_aux_emb.to(h.dtype) if self.use_factored_step_input else None
        cross_kv = cache["cross_kv"]
        cross_rel_tables = cache.get("cross_rel_tables") or [None] * len(
            self.cross_layers
        )
        mem_mask_streams = cache.get("mem_mask_streams")
        next_layer_states: list[Any] = []
        for li, (block, state) in enumerate(
            zip(self.layers, cache["layer_states"], strict=True)
        ):
            h, next_state = cast(Any, block).forward_step(
                h, aux_cond, state, pos_idx=step_idx
            )
            next_layer_states.append(next_state)
            cross_idx = self._layer_to_cross_idx.get(li)
            if cross_idx is not None and cross_idx < len(cross_kv):
                h = cast(Any, self.cross_layers[cross_idx]).forward_step(
                    h,
                    cross_kv[cross_idx],
                    pos_idx=step_idx,
                    memory_mask=mem_mask_streams,
                    rel_bias_table=cross_rel_tables[cross_idx],
                )

        biaudio_delta = cache.get("biaudio_delta")
        if biaudio_delta is not None:
            bi_delta_t = models._select_step_slice(biaudio_delta, step_idx)
            h = h + bi_delta_t.to(h.dtype).unsqueeze(-2)

        h = self.final_norm(h)
        if self.aux_head_skip is not None:
            h = h + self.aux_head_skip(aux_streams.to(h.dtype))

        logits, next_mem_state = self._apply_k4_heads_step(
            h,
            toks,
            aux_s,
            cache,
            step_idx=step_idx,
            stream_dim=self.stream_dim,
            cand_k4_perm=self.cand_k4_perm,
            cand_target_k4_perm=self.cand_target_k4_perm,
            k4_cls_table=self.k4_cls_table,
            head=self.heads[0],
            motif_cand_feats=motif_cand_feats,
            motif_cand_targets=motif_cand_targets,
            motif_cand_valid=motif_cand_valid,
        )
        next_cache = {
            **cache,
            "layer_states": next_layer_states,
            "memory_state": next_mem_state,
        }
        return {"logits": logits}, next_cache
