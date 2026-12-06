"""6th selection model family: Klein-4 Regular-Representation ITGPT (``k4_itgpt``).

Provides :class:`K4StreamItgptSelectionModel`, pairing PR #19's exact Klein-4
regular-representation 4-stream primitives (``(B, L, 4, D_g)`` with
:class:`K4EquivariantLinear` FFNs and :class:`K4EquivariantHead` output heads)
with RoPE causal multi-head self-attention, shared-audio cross-attention
(projected ``1x`` into ``D_g`` and broadcast across streams), BF16-safe float32
LayerNorm, ``BiAudio``, ``MotifV3``, and ``FullSongCausalMemory``.
"""

from __future__ import annotations

from typing import Any, cast

import torch
from torch import nn
from torch.nn import functional as nn_func

from stepcovnet.selection import constants, gla_model, models


class _Bf16SafeLayerNorm(nn.LayerNorm):
    """LayerNorm evaluating mean and variance in float32 for TPU/CUDA BF16 safety."""

    def forward(self, input: torch.Tensor) -> torch.Tensor:
        """Apply float32 LayerNorm and cast back to ``input.dtype``."""
        w = self.weight.float() if self.weight is not None else None
        b = self.bias.float() if self.bias is not None else None
        out = nn_func.layer_norm(input.float(), self.normalized_shape, w, b, self.eps)
        return out.to(input.dtype)


def _build_rope_cos_sin(
    seq_len: int, inv_freq: torch.Tensor, device: torch.device
) -> tuple[torch.Tensor, torch.Tensor] | None:
    """Precompute ``(cos, sin)`` rotary tables for ``seq_len`` positions."""
    rot_pairs = int(inv_freq.numel())
    if rot_pairs == 0 or seq_len <= 0:
        return None
    pos = torch.arange(seq_len, device=device, dtype=inv_freq.dtype)
    angles = torch.outer(pos, inv_freq)
    return angles.cos(), angles.sin()


def _apply_rope(
    x: torch.Tensor,
    inv_freq: torch.Tensor,
    *,
    rope_cos_sin: tuple[torch.Tensor, torch.Tensor] | None = None,
) -> torch.Tensor:
    """Apply rotary position embeddings along sequence axis ``-2`` in float32."""
    rot_pairs = int(inv_freq.numel())
    if rot_pairs == 0:
        return x
    rot_dim = rot_pairs * 2
    if rope_cos_sin is not None:
        cos, sin = rope_cos_sin
    else:
        seq_len = int(x.shape[-2])
        pos = torch.arange(seq_len, device=x.device, dtype=inv_freq.dtype)
        angles = torch.outer(pos, inv_freq)
        cos = angles.cos()
        sin = angles.sin()
    x_rot = x[..., :rot_dim].float().unflatten(-1, (rot_pairs, 2))
    x1, x2 = x_rot.unbind(dim=-1)
    out_rot = torch.stack((x1 * cos - x2 * sin, x1 * sin + x2 * cos), dim=-1).flatten(
        -2
    )
    out_rot = out_rot.to(x.dtype)
    if rot_dim < int(x.shape[-1]):
        return torch.cat((out_rot, x[..., rot_dim:]), dim=-1)
    return out_rot


def _apply_rope_at_pos(
    x: torch.Tensor, inv_freq: torch.Tensor, pos_idx: int | torch.Tensor
) -> torch.Tensor:
    """Apply rotary position embeddings at scalar position ``pos_idx`` in float32."""
    rot_pairs = int(inv_freq.numel())
    if rot_pairs == 0:
        return x
    rot_dim = rot_pairs * 2
    angles = (
        pos_idx.to(device=inv_freq.device, dtype=inv_freq.dtype) * inv_freq
        if isinstance(pos_idx, torch.Tensor)
        else float(pos_idx) * inv_freq
    )
    cos = angles.cos()
    sin = angles.sin()
    x_rot = x[..., :rot_dim].float().unflatten(-1, (rot_pairs, 2))
    x1, x2 = x_rot.unbind(dim=-1)
    out_rot = torch.stack((x1 * cos - x2 * sin, x1 * sin + x2 * cos), dim=-1).flatten(
        -2
    )
    out_rot = out_rot.to(x.dtype)
    if rot_dim < int(x.shape[-1]):
        return torch.cat((out_rot, x[..., rot_dim:]), dim=-1)
    return out_rot


class _K4RoPECausalSelfAttention(nn.Module):
    """Full-sequence RoPE causal multi-head self-attention for TPU/CUDA/CPU."""

    inv_freq: torch.Tensor

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        *,
        dropout: float = 0.0,
        rope_theta: float = 10000.0,
    ) -> None:
        super().__init__()
        self.d_model = int(d_model)
        self.n_heads = int(n_heads)
        if self.d_model % self.n_heads != 0:
            raise ValueError(
                f"d_model={self.d_model} must be divisible by n_heads={self.n_heads}"
            )
        self.head_dim = self.d_model // self.n_heads
        self.dropout = float(dropout)
        rot_pairs = self.head_dim // 2
        if rot_pairs > 0:
            inv_freq = 1.0 / (
                float(rope_theta)
                ** (torch.arange(0, rot_pairs, dtype=torch.float32) / float(rot_pairs))
            )
        else:
            inv_freq = torch.empty((0,), dtype=torch.float32)
        self.register_buffer("inv_freq", inv_freq, persistent=False)

        self.qkv = nn.Linear(self.d_model, 3 * self.d_model, bias=False)
        self.out_proj = nn.Linear(self.d_model, self.d_model, bias=False)
        self.out_drop = nn.Dropout(self.dropout)
        models._init_module(self.qkv)
        models._init_module(self.out_proj)

    def forward(
        self,
        x: torch.Tensor,
        *,
        valid_mask: torch.Tensor | None = None,
        rope_cos_sin: tuple[torch.Tensor, torch.Tensor] | None = None,
        self_attn_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Apply causal RoPE self-attention on flattened stream batch ``(B*4, L, D_g)``."""
        b, seq_len, _ = x.shape
        if seq_len == 0:
            return x
        q, k, v = (
            self.qkv(x)
            .view(b, seq_len, 3, self.n_heads, self.head_dim)
            .permute(2, 0, 3, 1, 4)
        )
        q = _apply_rope(q, self.inv_freq, rope_cos_sin=rope_cos_sin)
        k = _apply_rope(k, self.inv_freq, rope_cos_sin=rope_cos_sin)

        attn_mask = self_attn_mask
        use_is_causal = attn_mask is None and valid_mask is None
        if attn_mask is None and valid_mask is not None:
            pos = torch.arange(seq_len, device=x.device)
            keep = pos[:, None] >= pos[None, :]
            vm = valid_mask.to(torch.bool)
            diag = torch.eye(seq_len, device=x.device, dtype=torch.bool).view(
                1, 1, seq_len, seq_len
            )
            attn_mask = (
                keep.view(1, 1, seq_len, seq_len) & vm.view(b, 1, 1, seq_len)
            ) | (diag & (~vm.view(b, 1, seq_len, 1)))

        out = models._tpu_or_sdpa_attention(
            q,
            k,
            v,
            attn_mask=attn_mask,
            dropout_p=self.dropout,
            training=self.training,
            is_causal=use_is_causal,
        )
        merged = out.transpose(1, 2).contiguous().view(b, seq_len, self.d_model)
        return self.out_drop(self.out_proj(merged))

    def init_static_kv(
        self,
        batch_size: int,
        max_cache_len: int,
        *,
        device: torch.device,
        dtype: torch.dtype,
    ) -> dict[str, torch.Tensor]:
        """Allocate fixed-size circular KV buffers for CUDAGraph-safe causal steps."""
        cap = max(1, int(max_cache_len))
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
        pos_idx: int | torch.Tensor,
        max_cache_len: int | None = None,
    ) -> tuple[
        torch.Tensor, tuple[torch.Tensor, torch.Tensor] | dict[str, torch.Tensor]
    ]:
        """Run exact single-step RoPE causal attention with optional sliding trim."""
        b, seq_len, _ = x_step.shape
        q, k, v = (
            self.qkv(x_step)
            .view(b, seq_len, 3, self.n_heads, self.head_dim)
            .permute(2, 0, 3, 1, 4)
        )
        q = _apply_rope_at_pos(q, self.inv_freq, pos_idx)
        k = _apply_rope_at_pos(k, self.inv_freq, pos_idx)
        if isinstance(kv_cache, dict):
            k_buf = kv_cache["k"]
            v_buf = kv_buf_v = kv_cache["v"]
            step_of_slot = kv_cache["step_of_slot"]
            cap = int(k_buf.shape[-2])
            pos_t = (
                pos_idx.to(device=k_buf.device, dtype=torch.long)
                if isinstance(pos_idx, torch.Tensor)
                else torch.tensor(int(pos_idx), device=k_buf.device, dtype=torch.long)
            )
            slot = (pos_t % cap).view(1)
            k_buf.index_copy_(2, slot, k.to(k_buf.dtype))
            v_buf = kv_buf_v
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
            merged = out.transpose(1, 2).contiguous().view(b, seq_len, self.d_model)
            return self.out_drop(self.out_proj(merged)), kv_cache

        if kv_cache is not None:
            k_prev, v_prev = kv_cache
            k = torch.cat((k_prev, k), dim=-2)
            v = torch.cat((v_prev, v), dim=-2)
        if (
            max_cache_len is not None
            and max_cache_len > 0
            and int(k.shape[-2]) > max_cache_len
        ):
            k = k[:, :, -max_cache_len:, :]
            v = v[:, :, -max_cache_len:, :]
        out = models._tpu_or_sdpa_attention(
            q,
            k,
            v,
            attn_mask=None,
            dropout_p=self.dropout,
            training=self.training,
        )
        merged = out.transpose(1, 2).contiguous().view(b, seq_len, self.d_model)
        return self.out_drop(self.out_proj(merged)), (k, v)


class _K4ItgptSelfBlock(nn.Module):
    """Causal per-stream RoPE self-attention + cross-stream K4-equivariant FFN."""

    def __init__(
        self,
        stream_dim: int,
        n_heads: int,
        *,
        dropout: float = 0.0,
        use_film: bool = True,
        ff_mult: int = 4,
    ) -> None:
        super().__init__()
        self.stream_dim = int(stream_dim)
        self.use_film = bool(use_film)
        self.norm1 = _Bf16SafeLayerNorm(self.stream_dim)
        self.film1: models._FiLMLayer | None = (
            models._FiLMLayer(self.stream_dim) if self.use_film else None
        )
        self.attn = _K4RoPECausalSelfAttention(
            self.stream_dim, n_heads, dropout=float(dropout)
        )
        self.norm2 = _Bf16SafeLayerNorm(self.stream_dim)
        self.film2: models._FiLMLayer | None = (
            models._FiLMLayer(self.stream_dim) if self.use_film else None
        )
        ff_hidden = max(self.stream_dim, int(ff_mult) * self.stream_dim)
        self.ffn_in = gla_model.K4EquivariantLinear(
            self.stream_dim, ff_hidden, bias=False
        )
        self.ffn_drop1 = nn.Dropout(float(dropout))
        self.ffn_out = gla_model.K4EquivariantLinear(
            ff_hidden, self.stream_dim, bias=False
        )
        self.ffn_drop2 = nn.Dropout(float(dropout))

    def forward(
        self,
        x: torch.Tensor,
        cond: torch.Tensor | None = None,
        *,
        valid_mask: torch.Tensor | None = None,
        rope_cos_sin: tuple[torch.Tensor, torch.Tensor] | None = None,
        self_attn_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Transform ``(B, L, 4, D_g)`` causally and Klein-4 equivariantly."""
        b, seq_len, n_g, d_g = x.shape
        if seq_len == 0:
            return x
        h_in = (
            self.film1(x, cond) if (self.film1 is not None and cond is not None) else x
        )
        h_flat = self.norm1(h_in).transpose(1, 2).reshape(b * n_g, seq_len, d_g)
        vm_flat = (
            valid_mask.unsqueeze(1).expand(b, n_g, seq_len).reshape(b * n_g, seq_len)
            if (self_attn_mask is None and valid_mask is not None)
            else None
        )
        mix = (
            self.attn(
                h_flat,
                valid_mask=vm_flat,
                rope_cos_sin=rope_cos_sin,
                self_attn_mask=self_attn_mask,
            )
            .view(b, n_g, seq_len, d_g)
            .transpose(1, 2)
        )
        x = x + mix
        h_ff = (
            self.film2(x, cond) if (self.film2 is not None and cond is not None) else x
        )
        ff_out = self.ffn_drop2(
            self.ffn_out(self.ffn_drop1(nn_func.gelu(self.ffn_in(self.norm2(h_ff)))))
        )
        return x + ff_out

    def forward_step(
        self,
        x_step: torch.Tensor,
        cond_step: torch.Tensor | None = None,
        kv_cache: tuple[torch.Tensor, torch.Tensor]
        | dict[str, torch.Tensor]
        | None = None,
        *,
        pos_idx: int | torch.Tensor,
        max_cache_len: int | None = None,
    ) -> tuple[
        torch.Tensor, tuple[torch.Tensor, torch.Tensor] | dict[str, torch.Tensor]
    ]:
        """Transform ``(B, 1, 4, D_g)`` for one decoding step with RoPE KV cache."""
        b, seq_len, n_g, d_g = x_step.shape
        h_in = (
            self.film1(x_step, cond_step)
            if (self.film1 is not None and cond_step is not None)
            else x_step
        )
        h_flat = self.norm1(h_in).transpose(1, 2).reshape(b * n_g, seq_len, d_g)
        mix_flat, next_kv = self.attn.forward_step(
            h_flat, kv_cache, pos_idx=pos_idx, max_cache_len=max_cache_len
        )
        mix = mix_flat.view(b, n_g, seq_len, d_g).transpose(1, 2)
        x = x_step + mix
        h_ff = (
            self.film2(x, cond_step)
            if (self.film2 is not None and cond_step is not None)
            else x
        )
        ff_out = self.ffn_drop2(
            self.ffn_out(self.ffn_drop1(nn_func.gelu(self.ffn_in(self.norm2(h_ff)))))
        )
        return x + ff_out, next_kv


class _K4ItgptCrossBlock(nn.Module):
    """Shared-audio cross-attention + cross-stream K4-equivariant FFN."""

    def __init__(
        self,
        stream_dim: int,
        n_heads: int,
        *,
        dropout: float = 0.0,
        use_rel_pos_bias: bool = False,
        max_len: int = 2048,
        num_buckets: int = 32,
        ff_mult: int = 4,
    ) -> None:
        super().__init__()
        self.stream_dim = int(stream_dim)
        self.n_heads = int(n_heads)
        self.head_dim = self.stream_dim // self.n_heads
        self.dropout = float(dropout)
        self.use_rel_pos_bias = bool(use_rel_pos_bias)
        self.max_distance = int(max_len)
        self.num_buckets = int(num_buckets)

        self.norm_q = _Bf16SafeLayerNorm(self.stream_dim)
        self.norm_kv = _Bf16SafeLayerNorm(self.stream_dim)
        self.q_proj = nn.Linear(self.stream_dim, self.stream_dim)
        self.k_proj = nn.Linear(self.stream_dim, self.stream_dim)
        self.v_proj = nn.Linear(self.stream_dim, self.stream_dim)
        self.out_proj = nn.Linear(self.stream_dim, self.stream_dim)
        self.rel_pos_bias: nn.Embedding | None = (
            nn.Embedding(2 * self.num_buckets, self.n_heads)
            if self.use_rel_pos_bias
            else None
        )
        self.attn_drop = nn.Dropout(self.dropout)
        for layer in (self.q_proj, self.k_proj, self.v_proj, self.out_proj):
            models._init_module(layer)

        self.norm_ffn = _Bf16SafeLayerNorm(self.stream_dim)
        ff_hidden = max(self.stream_dim, int(ff_mult) * self.stream_dim)
        self.ffn_in = gla_model.K4EquivariantLinear(
            self.stream_dim, ff_hidden, bias=False
        )
        self.ffn_drop1 = nn.Dropout(self.dropout)
        self.ffn_out = gla_model.K4EquivariantLinear(
            ff_hidden, self.stream_dim, bias=False
        )
        self.ffn_drop2 = nn.Dropout(self.dropout)

    def forward(
        self,
        queries: torch.Tensor,
        kv_streams: torch.Tensor,
        *,
        memory_mask: torch.Tensor | None = None,
        rdrop_dedup_audio: bool = False,
        rel_buckets: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Cross-attend ``(B, L, 4, D_g)`` queries to shared audio KVs."""
        b, q_len, n_g, d_g = queries.shape
        kv_len = int(kv_streams.shape[1])
        if q_len == 0 or kv_len == 0:
            return queries

        buckets: torch.Tensor | None = rel_buckets
        if self.rel_pos_bias is not None and buckets is None:
            q_pos = torch.arange(q_len, device=queries.device)
            k_pos = torch.arange(kv_len, device=kv_streams.device)
            rel_pos = k_pos[None, :] - q_pos[:, None]
            buckets = models._t5_relative_position_bucket(
                rel_pos,
                num_buckets=self.num_buckets,
                max_distance=self.max_distance,
            )

        if int(kv_streams.shape[0]) == b:
            # Shared-audio fast path: project K/V once per audio item (or B//2 on
            # fused R-Drop) and fold the K4 query streams along SDPA sequence dim.
            qn_5d = self.norm_q(queries)
            q_4d = (
                self.q_proj(qn_5d)
                .view(b, q_len, n_g, self.n_heads, self.head_dim)
                .permute(0, 3, 2, 1, 4)
                .reshape(b, self.n_heads, n_g * q_len, self.head_dim)
            )
            if rdrop_dedup_audio and b > 1 and b % 2 == 0:
                half = b // 2
                kvn_half = self.norm_kv(kv_streams[:half])
                k_half = (
                    self.k_proj(kvn_half)
                    .view(half, kv_len, self.n_heads, self.head_dim)
                    .transpose(1, 2)
                )
                v_half = (
                    self.v_proj(kvn_half)
                    .view(half, kv_len, self.n_heads, self.head_dim)
                    .transpose(1, 2)
                )
                k_base = torch.cat((k_half, k_half), dim=0)
                v_base = torch.cat((v_half, v_half), dim=0)
            else:
                kvn = self.norm_kv(kv_streams)
                k_base = (
                    self.k_proj(kvn)
                    .view(b, kv_len, self.n_heads, self.head_dim)
                    .transpose(1, 2)
                )
                v_base = (
                    self.v_proj(kvn)
                    .view(b, kv_len, self.n_heads, self.head_dim)
                    .transpose(1, 2)
                )

            attn_mask: torch.Tensor | None = memory_mask
            if self.rel_pos_bias is not None and buckets is not None:
                bias = (
                    self.rel_pos_bias(buckets)
                    .permute(2, 0, 1)
                    .unsqueeze(0)
                    .to(q_4d.dtype)
                    .repeat(1, 1, n_g, 1)
                )
                if memory_mask is not None:
                    bias = bias.masked_fill(~memory_mask.to(torch.bool), -1e4)
                attn_mask = bias

            attn_out = models._tpu_or_sdpa_attention(
                q_4d,
                k_base,
                v_base,
                attn_mask=attn_mask,
                dropout_p=self.dropout,
                training=self.training,
            )
            merged = (
                attn_out.view(b, self.n_heads, n_g, q_len, self.head_dim)
                .permute(0, 3, 2, 1, 4)
                .reshape(b, q_len, n_g, d_g)
            )
            x = queries + self.attn_drop(self.out_proj(merged))
            ff_out = self.ffn_drop2(
                self.ffn_out(
                    self.ffn_drop1(nn_func.gelu(self.ffn_in(self.norm_ffn(x))))
                )
            )
            return x + ff_out

        qn = self.norm_q(queries).transpose(1, 2).reshape(b * n_g, q_len, d_g)
        kvn = self.norm_kv(kv_streams)
        q = (
            self.q_proj(qn)
            .view(b * n_g, q_len, self.n_heads, self.head_dim)
            .transpose(1, 2)
        )
        k = (
            self.k_proj(kvn)
            .view(b * n_g, kv_len, self.n_heads, self.head_dim)
            .transpose(1, 2)
        )
        v = (
            self.v_proj(kvn)
            .view(b * n_g, kv_len, self.n_heads, self.head_dim)
            .transpose(1, 2)
        )

        attn_mask_leg: torch.Tensor | None = memory_mask
        if self.rel_pos_bias is not None and buckets is not None:
            bias_leg = (
                self.rel_pos_bias(buckets).permute(2, 0, 1).unsqueeze(0).to(q.dtype)
            )
            if memory_mask is not None:
                bias_leg = bias_leg.masked_fill(~memory_mask.to(torch.bool), -1e4)
            attn_mask_leg = bias_leg

        attn_out = models._tpu_or_sdpa_attention(
            q,
            k,
            v,
            attn_mask=attn_mask_leg,
            dropout_p=self.dropout,
            training=self.training,
        )
        merged = (
            attn_out.transpose(1, 2)
            .contiguous()
            .view(b, n_g, q_len, d_g)
            .transpose(1, 2)
        )
        x = queries + self.attn_drop(self.out_proj(merged))
        ff_out = self.ffn_drop2(
            self.ffn_out(self.ffn_drop1(nn_func.gelu(self.ffn_in(self.norm_ffn(x)))))
        )
        return x + ff_out

    def precompute_kv(
        self, kv_streams: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Precompute normalized audio key/value projections ``(B*4, H, T, D_h)``."""
        b4, kv_len, _ = kv_streams.shape
        kvn = self.norm_kv(kv_streams)
        k = (
            self.k_proj(kvn)
            .view(b4, kv_len, self.n_heads, self.head_dim)
            .transpose(1, 2)
        )
        v = (
            self.v_proj(kvn)
            .view(b4, kv_len, self.n_heads, self.head_dim)
            .transpose(1, 2)
        )
        return k, v

    def precompute_rel_bias_table(
        self,
        max_q_len: int,
        kv_len: int,
        *,
        device: torch.device,
        dtype: torch.dtype,
    ) -> tuple[torch.Tensor, torch.Tensor, int] | None:
        """Precompute 1D relative-offset bias table ``(R, H)`` and KV indices."""
        if self.rel_pos_bias is None or kv_len <= 0:
            return None
        max_q = max(1, int(max_q_len))
        min_rel = -(max_q - 1)
        max_rel = int(kv_len) - 1
        rel_range = torch.arange(min_rel, max_rel + 1, device=device, dtype=torch.long)
        buckets = models._t5_relative_position_bucket(
            rel_range,
            num_buckets=self.num_buckets,
            max_distance=self.max_distance,
        )
        bias_1d = self.rel_pos_bias(buckets).to(dtype)
        k_indices = torch.arange(int(kv_len), device=device, dtype=torch.long) - min_rel
        return bias_1d, k_indices, int(bias_1d.shape[0])

    def forward_step(
        self,
        query_step: torch.Tensor,
        cached_kv: tuple[torch.Tensor, torch.Tensor],
        *,
        pos_idx: int | torch.Tensor,
        memory_mask: torch.Tensor | None = None,
        rel_bias_table: tuple[torch.Tensor, torch.Tensor, int] | None = None,
    ) -> torch.Tensor:
        """Cross-attend single-step ``(B, 1, 4, D_g)`` queries to cached audio KVs."""
        b, q_len, n_g, d_g = query_step.shape
        k, v = cached_kv
        kv_len = int(k.shape[-2])
        if q_len == 0 or kv_len == 0:
            return query_step
        shared_kv = int(k.shape[0]) == b and q_len == 1
        if shared_kv:
            qn = self.norm_q(query_step)
            q = (
                self.q_proj(qn)
                .view(b, n_g, self.n_heads, self.head_dim)
                .transpose(1, 2)
            )
        else:
            qn = self.norm_q(query_step).transpose(1, 2).reshape(b * n_g, q_len, d_g)
            q = (
                self.q_proj(qn)
                .view(b * n_g, q_len, self.n_heads, self.head_dim)
                .transpose(1, 2)
            )
        attn_mask: torch.Tensor | None = memory_mask
        if self.rel_pos_bias is not None:
            if rel_bias_table is not None:
                bias_1d, k_indices, table_len = rel_bias_table
                pos_t = (
                    pos_idx.to(device=k.device, dtype=torch.long)
                    if isinstance(pos_idx, torch.Tensor)
                    else torch.tensor(int(pos_idx), device=k.device, dtype=torch.long)
                )
                idx = (k_indices - pos_t).clamp(0, table_len - 1)
                bias = (
                    bias_1d[idx].transpose(0, 1).unsqueeze(0).unsqueeze(2).to(q.dtype)
                )
            else:
                k_pos = torch.arange(kv_len, device=k.device)
                pos_val = (
                    pos_idx.to(device=k.device, dtype=torch.long)
                    if isinstance(pos_idx, torch.Tensor)
                    else int(pos_idx)
                )
                rel_pos = k_pos[None, :] - pos_val
                buckets = models._t5_relative_position_bucket(
                    rel_pos,
                    num_buckets=self.num_buckets,
                    max_distance=self.max_distance,
                )
                bias = (
                    self.rel_pos_bias(buckets).permute(2, 0, 1).unsqueeze(0).to(q.dtype)
                )
            if memory_mask is not None:
                bias = bias.masked_fill(~memory_mask.to(torch.bool), -1e4)
            attn_mask = bias

        attn_out = models._tpu_or_sdpa_attention(
            q,
            k,
            v,
            attn_mask=attn_mask,
            dropout_p=self.dropout,
            training=self.training,
        )
        if shared_kv:
            merged = attn_out.transpose(1, 2).contiguous().view(b, 1, n_g, d_g)
        else:
            merged = (
                attn_out.transpose(1, 2)
                .contiguous()
                .view(b, n_g, q_len, d_g)
                .transpose(1, 2)
            )
        x = query_step + self.attn_drop(self.out_proj(merged))
        ff_out = self.ffn_drop2(
            self.ffn_out(self.ffn_drop1(nn_func.gelu(self.ffn_in(self.norm_ffn(x)))))
        )
        return x + ff_out


class K4StreamItgptSelectionModel(gla_model._BaseGlaSelectionModel):
    """Exact Klein-4 regular-representation 4-stream RoPE + CrossAttn ITGPT family.

    Processes all four Klein-4 symmetry orientations ``(identity, L<->R, D<->U,
    180-deg)`` simultaneously as tensor shape ``(B, L, 4, D_g)`` (where
    ``D_g = d_model // 4``), keeping audio/BiAudio encoders at compact
    ``d_audio = min(256, d_model)`` capacity and projecting encoded audio ``1x``
    to ``D_g`` before broadcasting into interleaved cross-attention blocks.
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
        d_model: int = 384,
        n_heads: int = 8,
        stream_heads: int = 4,
        n_audio_layers: int = 1,
        n_pre_cross_layers: int = 4,
        n_cross_layers: int = 2,
        n_post_cross_layers: int = 2,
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
        use_abs_pos: bool = False,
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
    ) -> None:
        super().__init__()
        d_model_i = int(d_model)
        if d_model_i < 16 or d_model_i % 4 != 0:
            raise ValueError(
                f"d_model must be >= 16 and divisible by 4 for k4_itgpt, got {d_model}"
            )
        self.stream_dim = d_model_i // 4
        self.stream_heads = gla_model._resolve_divisor_heads(
            stream_heads, self.stream_dim
        )
        self.d_audio = 256 if d_model_i >= 256 else d_model_i
        self.audio_heads = gla_model._resolve_divisor_heads(n_heads, self.d_audio)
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
            gla_model.build_aux_k4_perm_table(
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
            gla_model.build_cand_k4_perm_table(int(motif_v3_cand_dim)),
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
        self.tok_ln = _Bf16SafeLayerNorm(self.stream_dim)
        self.tok_drop = nn.Dropout(float(dropout))
        self.step_aux_enc = models._BucketedAuxEncoder(
            self.aux_dim, self.stream_dim, float(dropout)
        )

        self.pre_cross_layers = nn.ModuleList(
            [
                _K4ItgptSelfBlock(
                    self.stream_dim,
                    self.stream_heads,
                    dropout=float(dropout),
                    use_film=True,
                    ff_mult=int(ff_mult),
                )
                for _ in range(max(0, int(n_pre_cross_layers)))
            ]
        )

        if self.has_audio:
            self.cross_audio_proj: nn.Linear | None = nn.Linear(
                self.d_audio, self.stream_dim
            )
            models._init_module(self.cross_audio_proj)
            n_cross = max(0, int(n_cross_layers))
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
                    for _ in range(n_cross)
                ]
            )
            self.cross_interleaved_self = nn.ModuleList(
                [
                    _K4ItgptSelfBlock(
                        self.stream_dim,
                        self.stream_heads,
                        dropout=float(dropout),
                        use_film=self.use_factored_step_input,
                        ff_mult=int(ff_mult),
                    )
                    for _ in range(n_cross)
                ]
            )
        else:
            self.cross_audio_proj = None
            self.cross_layers = nn.ModuleList()
            self.cross_interleaved_self = nn.ModuleList()

        self.post_cross_layers = nn.ModuleList(
            [
                _K4ItgptSelfBlock(
                    self.stream_dim,
                    self.stream_heads,
                    dropout=float(dropout),
                    use_film=self.use_factored_step_input,
                    ff_mult=int(ff_mult),
                )
                for _ in range(max(0, int(n_post_cross_layers)))
            ]
        )
        self.final_norm = _Bf16SafeLayerNorm(self.stream_dim)
        self.heads = nn.ModuleList(
            [
                gla_model.K4EquivariantHead(self.stream_dim)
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
        """Run exact K4-equivariant 4-stream RoPE + CrossAttn ITGPT decoder."""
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

        ref_self_block = (
            self.pre_cross_layers[0]
            if len(self.pre_cross_layers) > 0
            else (
                self.cross_interleaved_self[0]
                if len(self.cross_interleaved_self) > 0
                else (
                    self.post_cross_layers[0]
                    if len(self.post_cross_layers) > 0
                    else None
                )
            )
        )
        rope_cos_sin = (
            _build_rope_cos_sin(
                seq_len,
                cast(_K4ItgptSelfBlock, ref_self_block).attn.inv_freq,
                h.device,
            )
            if ref_self_block is not None
            else None
        )
        shared_self_mask: torch.Tensor | None = None
        if valid_mask is not None and seq_len > 0 and ref_self_block is not None:
            pos = torch.arange(seq_len, device=h.device)
            keep = (pos[:, None] >= pos[None, :]).view(1, 1, seq_len, seq_len)
            vm = valid_mask.to(torch.bool)
            diag = torch.eye(seq_len, device=h.device, dtype=torch.bool).view(
                1, 1, seq_len, seq_len
            )
            base_mask = (keep & vm.view(b, 1, 1, seq_len)) | (
                diag & (~vm.view(b, 1, seq_len, 1))
            )
            shared_self_mask = (
                base_mask.unsqueeze(1)
                .expand(b, 4, 1, seq_len, seq_len)
                .reshape(b * 4, 1, seq_len, seq_len)
            )

        pre_cond = step_aux_emb.to(h.dtype)
        for block in self.pre_cross_layers:
            h = block(
                h,
                pre_cond,
                valid_mask=valid_mask,
                rope_cos_sin=rope_cos_sin,
                self_attn_mask=shared_self_mask,
            )

        post_cond = pre_cond if self.use_factored_step_input else None
        if self.has_audio and audio_ctx is not None:
            audio_delta = self._project_aligned_audio(audio_ctx, seq_len, h.dtype)
            if audio_delta is not None:
                h = h + audio_delta.unsqueeze(-2)
            if self.cross_audio_proj is not None and len(self.cross_layers) > 0:
                if rdrop_dedup_audio and b > 1 and b % 2 == 0:
                    half = b // 2
                    audio_kv_half = self.cross_audio_proj(audio_ctx[:half].to(h.dtype))
                    audio_kv = torch.cat((audio_kv_half, audio_kv_half), dim=0)
                else:
                    audio_kv = self.cross_audio_proj(audio_ctx.to(h.dtype))
                mem_mask: torch.Tensor | None = None
                if audio_valid_mask is not None:
                    mem_mask = audio_valid_mask[:, None, None, :].to(torch.bool)
                elif valid_mask is not None:
                    mem_mask = valid_mask[:, None, None, :].to(torch.bool)

                kv_len = int(audio_kv.shape[1])
                first_cross = cast(_K4ItgptCrossBlock, self.cross_layers[0])
                shared_rel_buckets: torch.Tensor | None = None
                if first_cross.rel_pos_bias is not None and seq_len > 0 and kv_len > 0:
                    q_pos = torch.arange(seq_len, device=h.device)
                    k_pos = torch.arange(kv_len, device=h.device)
                    shared_rel_buckets = models._t5_relative_position_bucket(
                        k_pos[None, :] - q_pos[:, None],
                        num_buckets=first_cross.num_buckets,
                        max_distance=first_cross.max_distance,
                    )

                for cross, self_blk in zip(
                    self.cross_layers, self.cross_interleaved_self, strict=True
                ):
                    h = cross(
                        h,
                        audio_kv,
                        memory_mask=mem_mask,
                        rdrop_dedup_audio=rdrop_dedup_audio,
                        rel_buckets=shared_rel_buckets,
                    )
                    h = self_blk(
                        h,
                        post_cond,
                        valid_mask=valid_mask,
                        rope_cos_sin=rope_cos_sin,
                        self_attn_mask=shared_self_mask,
                    )

        for block in self.post_cross_layers:
            h = block(
                h,
                post_cond,
                valid_mask=valid_mask,
                rope_cos_sin=rope_cos_sin,
                self_attn_mask=shared_self_mask,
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
        """Precompute encoders, cross-attention KVs, and empty RoPE KV caches."""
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
            self.has_audio
            and resolved_audio_ctx is not None
            and self.cross_audio_proj is not None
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
        seq_len = int(aux.shape[1])
        if static_cache:
            cap = (
                int(max_cache_len)
                if (max_cache_len is not None and int(max_cache_len) > 0)
                else max(int(max_steps or 0), seq_len, 1)
            )
            cache["pre_states"] = [
                cast(Any, blk).attn.init_static_kv(
                    b * 4, cap, device=aux.device, dtype=target_dtype
                )
                for blk in self.pre_cross_layers
            ]
            cache["cross_interleaved_states"] = [
                cast(Any, blk).attn.init_static_kv(
                    b * 4, cap, device=aux.device, dtype=target_dtype
                )
                for blk in self.cross_interleaved_self
            ]
            cache["post_states"] = [
                cast(Any, blk).attn.init_static_kv(
                    b * 4, cap, device=aux.device, dtype=target_dtype
                )
                for blk in self.post_cross_layers
            ]
        else:
            cache["pre_states"] = [None] * len(self.pre_cross_layers)
            cache["cross_interleaved_states"] = [None] * len(
                self.cross_interleaved_self
            )
            cache["post_states"] = [None] * len(self.post_cross_layers)
        cache["cross_kv"] = cross_kv
        cache["cross_rel_tables"] = cross_rel_tables
        cache["cross_kv_shared"] = True
        cache["mem_mask_streams"] = mem_mask_streams
        cache["max_cache_len"] = max_cache_len
        cache["static_cache"] = bool(static_cache)
        return cache

    def slice_freerun_cache(
        self, cache: dict[str, Any], active_b: int
    ) -> dict[str, Any]:
        """Slice K4 RoPE KV caches, cross-attention KVs, and audio caches."""
        active_streams = int(active_b) * 4
        cross_rows = (
            int(active_b) if cache.get("cross_kv_shared", False) else active_streams
        )
        sliced = self._slice_base_freerun_cache(cache, active_b)
        sliced["pre_states"] = [
            self._slice_state_entry(s, active_streams) for s in cache["pre_states"]
        ]
        sliced["cross_interleaved_states"] = [
            self._slice_state_entry(s, active_streams)
            for s in cache["cross_interleaved_states"]
        ]
        sliced["post_states"] = [
            self._slice_state_entry(s, active_streams) for s in cache["post_states"]
        ]
        sliced["cross_kv"] = [
            (k[:cross_rows], v[:cross_rows]) for k, v in cache["cross_kv"]
        ]
        sliced["cross_rel_tables"] = cache.get("cross_rel_tables", [])
        sliced["cross_kv_shared"] = cache.get("cross_kv_shared", False)
        sliced["mem_mask_streams"] = self._slice_state_entry(
            cache.get("mem_mask_streams"), cross_rows
        )
        sliced["max_cache_len"] = cache.get("max_cache_len")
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
        """Run one exact K4 RoPE + CrossAttn incremental decoding step."""
        toks, aux_s, aux_tok = self._normalize_step_inputs(
            prev_token, aux_step, step_aux
        )
        toks_streams = self.k4_tok_table[:, toks].permute(1, 2, 0)
        aux_streams = aux_tok[:, :, self.aux_k4_perm]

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

        max_cache_len = cache.get("max_cache_len")
        pre_cond = step_aux_emb.to(h.dtype)
        next_pre_states: list[Any] = []
        for block, kv in zip(self.pre_cross_layers, cache["pre_states"], strict=True):
            h, next_kv = cast(Any, block).forward_step(
                h, pre_cond, kv, pos_idx=step_idx, max_cache_len=max_cache_len
            )
            next_pre_states.append(next_kv)

        post_cond = pre_cond if self.use_factored_step_input else None
        next_cross_self_states: list[Any] = list(cache["cross_interleaved_states"])
        if self.has_audio and cache.get("audio_ctx") is not None:
            aligned_audio_delta = cache.get("aligned_audio_delta")
            if aligned_audio_delta is not None:
                delta_t = models._select_step_slice(aligned_audio_delta, step_idx)
                h = h + delta_t.to(h.dtype).unsqueeze(-2)
            cross_kv = cache["cross_kv"]
            if self.cross_audio_proj is not None and len(self.cross_layers) > 0:
                mem_mask_streams = cache.get("mem_mask_streams")
                cross_rel_tables = cache.get("cross_rel_tables") or [None] * len(
                    self.cross_layers
                )
                next_cross_self_states = []
                for cross, self_blk, kv_pair, rel_tbl, self_kv in zip(
                    self.cross_layers,
                    self.cross_interleaved_self,
                    cross_kv,
                    cross_rel_tables,
                    cache["cross_interleaved_states"],
                    strict=True,
                ):
                    h = cast(Any, cross).forward_step(
                        h,
                        kv_pair,
                        pos_idx=step_idx,
                        memory_mask=mem_mask_streams,
                        rel_bias_table=rel_tbl,
                    )
                    h, next_self_kv = cast(Any, self_blk).forward_step(
                        h,
                        post_cond,
                        self_kv,
                        pos_idx=step_idx,
                        max_cache_len=max_cache_len,
                    )
                    next_cross_self_states.append(next_self_kv)

        next_post_states: list[Any] = []
        for block, kv in zip(self.post_cross_layers, cache["post_states"], strict=True):
            h, next_kv = cast(Any, block).forward_step(
                h, post_cond, kv, pos_idx=step_idx, max_cache_len=max_cache_len
            )
            next_post_states.append(next_kv)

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
            "pre_states": next_pre_states,
            "cross_interleaved_states": next_cross_self_states,
            "post_states": next_post_states,
            "memory_state": next_mem_state,
        }
        return {"logits": logits}, next_cache
