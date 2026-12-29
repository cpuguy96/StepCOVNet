"""Klein-4 equivariant self-attention and shared-audio cross-attention blocks."""

from __future__ import annotations

import math
from typing import Any

import torch
from torch import nn
from torch.nn import functional as nn_func

from stepcovnet import runtime
from stepcovnet.stage2 import models
from stepcovnet.stage2.models.families import gla as gla_model
from stepcovnet.stage2.models.families import k4_itgpt_rope


class K4ItgptSelfBlock(nn.Module):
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
        self.norm1 = k4_itgpt_rope.Bf16SafeLayerNorm(self.stream_dim)
        self.film1: models._FiLMLayer | None = (
            models._FiLMLayer(self.stream_dim) if self.use_film else None
        )
        self.attn = k4_itgpt_rope.K4RoPECausalSelfAttention(
            self.stream_dim, n_heads, dropout=float(dropout)
        )
        self.norm2 = k4_itgpt_rope.Bf16SafeLayerNorm(self.stream_dim)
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
        self_attn_mask_is_invalid: bool = False,
    ) -> torch.Tensor:
        """Transform ``(B, L, 4, D_g)`` causally and Klein-4 equivariantly."""
        _, seq_len, _, _ = x.shape
        if seq_len == 0:
            return x
        h_in = (
            self.film1(x, cond) if (self.film1 is not None and cond is not None) else x
        )
        h_norm = self.norm1(h_in)
        vm_arg = valid_mask if self_attn_mask is None else None
        mix = self.attn(
            h_norm,
            valid_mask=vm_arg,
            rope_cos_sin=rope_cos_sin,
            self_attn_mask=self_attn_mask,
            self_attn_mask_is_invalid=self_attn_mask_is_invalid,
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
        rope_cos_sin: tuple[torch.Tensor, torch.Tensor] | None = None,
        slot_idx: torch.Tensor | None = None,
        kv_valid_mask: torch.Tensor | None = None,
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
            h_flat,
            kv_cache,
            pos_idx=pos_idx,
            max_cache_len=max_cache_len,
            rope_cos_sin=rope_cos_sin,
            slot_idx=slot_idx,
            kv_valid_mask=kv_valid_mask,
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


class K4ItgptCrossBlock(nn.Module):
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

        self.norm_q = k4_itgpt_rope.Bf16SafeLayerNorm(self.stream_dim)
        self.norm_kv = k4_itgpt_rope.Bf16SafeLayerNorm(self.stream_dim)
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

        self.norm_ffn = k4_itgpt_rope.Bf16SafeLayerNorm(self.stream_dim)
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

        kv_batch = int(kv_streams.shape[0])
        is_rdrop_shared = bool(
            rdrop_dedup_audio and b > 1 and b % 2 == 0 and kv_batch in (b, b // 2)
        )
        if kv_batch == b or is_rdrop_shared:
            qn_5d = self.norm_q(queries)
            q_raw = self.q_proj(qn_5d)
            if is_rdrop_shared:
                b_kv = b // 2
                r_mult = 2
                kvn = self.norm_kv(kv_streams[:b_kv])
                mem_mask_kv = memory_mask[:b_kv] if memory_mask is not None else None
            else:
                b_kv = b
                r_mult = 1
                kvn = self.norm_kv(kv_streams)
                mem_mask_kv = memory_mask
            k_base = (
                self.k_proj(kvn)
                .view(b_kv, kv_len, self.n_heads, self.head_dim)
                .transpose(1, 2)
            )
            v_base = (
                self.v_proj(kvn)
                .view(b_kv, kv_len, self.n_heads, self.head_dim)
                .transpose(1, 2)
            )

            on_tpu = runtime.is_tpu_device(queries.device)
            # PyTorch fused SDPA kernels (Flash/MemEfficient) require 4D inputs
            # (sdp_utils_cpp.h:346 rejects 5D tensors and falls back to MATH).
            # At b_kv == 1 we use 1 fused 4D call with zero-copy K/V .expand()
            # and a 1x (1, H, q_len, kv_len) bias. At b_kv > 1 we keep 1 single
            # batched 4D call rather than splitting into n_groups sequential launches.
            if (
                not on_tpu
                and b_kv == 1
                and self.rel_pos_bias is not None
                and buckets is not None
            ):
                n_groups = r_mult * n_g
                q_g = (
                    q_raw.view(2, 1, q_len, n_g, self.n_heads, self.head_dim)
                    .permute(0, 3, 1, 4, 2, 5)
                    .reshape(n_groups, self.n_heads, q_len, self.head_dim)
                    if is_rdrop_shared
                    else q_raw.view(1, q_len, n_g, self.n_heads, self.head_dim)
                    .permute(2, 0, 3, 1, 4)
                    .reshape(n_groups, self.n_heads, q_len, self.head_dim)
                )
                bias = (
                    self.rel_pos_bias(buckets)
                    .permute(2, 0, 1)
                    .unsqueeze(0)
                    .to(q_g.dtype)
                )
                if mem_mask_kv is not None:
                    bias = bias.masked_fill(~mem_mask_kv.to(torch.bool), -1e4)
                out_g = models._tpu_or_sdpa_attention(
                    q_g,
                    k_base.expand(n_groups, self.n_heads, kv_len, self.head_dim),
                    v_base.expand(n_groups, self.n_heads, kv_len, self.head_dim),
                    attn_mask=bias,
                    dropout_p=self.dropout,
                    training=self.training,
                )
                merged = (
                    out_g.view(2, n_g, self.n_heads, q_len, self.head_dim)
                    .permute(0, 3, 1, 2, 4)
                    .reshape(b, q_len, n_g, d_g)
                    if r_mult == 2
                    else out_g.permute(2, 0, 1, 3).reshape(b, q_len, n_g, d_g)
                )
            else:
                q_4d = (
                    q_raw.view(2, b_kv, q_len, n_g, self.n_heads, self.head_dim)
                    .permute(1, 4, 0, 3, 2, 5)
                    .reshape(b_kv, self.n_heads, 2 * n_g * q_len, self.head_dim)
                    if is_rdrop_shared
                    else q_raw.view(b, q_len, n_g, self.n_heads, self.head_dim)
                    .permute(0, 3, 2, 1, 4)
                    .reshape(b, self.n_heads, n_g * q_len, self.head_dim)
                )
                if on_tpu:
                    scale = 1.0 / math.sqrt(float(self.head_dim))
                    scores = torch.matmul(q_4d * scale, k_base.transpose(-2, -1))
                    if self.rel_pos_bias is not None and buckets is not None:
                        bias_base = (
                            self.rel_pos_bias(buckets).permute(2, 0, 1).to(scores.dtype)
                        )
                        scores = (
                            scores.view(b_kv, self.n_heads, r_mult * n_g, q_len, kv_len)
                            + bias_base.view(1, self.n_heads, 1, q_len, kv_len)
                        ).view(b_kv, self.n_heads, r_mult * n_g * q_len, kv_len)
                    if mem_mask_kv is not None:
                        scores = scores.masked_fill(~mem_mask_kv.to(torch.bool), -1e4)
                    scores_s = (
                        scores if scores.dtype == torch.bfloat16 else scores.float()
                    )
                    probs = nn_func.softmax(scores_s, dim=-1).to(q_4d.dtype)
                    if self.training and self.dropout > 0.0:
                        probs = nn_func.dropout(probs, p=self.dropout, training=True)
                    attn_out = torch.matmul(probs, v_base)
                else:
                    attn_mask: torch.Tensor | None = mem_mask_kv
                    if self.rel_pos_bias is not None and buckets is not None:
                        n_groups = r_mult * n_g
                        bias_base = (
                            self.rel_pos_bias(buckets)
                            .permute(2, 0, 1)
                            .unsqueeze(0)
                            .to(q_4d.dtype)
                        )
                        if mem_mask_kv is not None:
                            bias_5d = bias_base.unsqueeze(2).expand(
                                1, self.n_heads, n_groups, q_len, kv_len
                            )
                            attn_mask = bias_5d.masked_fill(
                                ~mem_mask_kv.to(torch.bool).unsqueeze(2), -1e4
                            ).view(b_kv, self.n_heads, n_groups * q_len, kv_len)
                        else:
                            attn_mask = bias_base.repeat(1, 1, n_groups, 1)
                    attn_out = models._tpu_or_sdpa_attention(
                        q_4d,
                        k_base,
                        v_base,
                        attn_mask=attn_mask,
                        dropout_p=self.dropout,
                        training=self.training,
                    )
                merged = (
                    attn_out.view(b_kv, self.n_heads, 2, n_g, q_len, self.head_dim)
                    .permute(2, 0, 4, 3, 1, 5)
                    .reshape(b, q_len, n_g, d_g)
                    if r_mult == 2
                    else attn_out.view(b, self.n_heads, n_g, q_len, self.head_dim)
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
        mem_bias_mask: torch.Tensor | None = None,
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
        attn_mask: torch.Tensor | None = (
            mem_bias_mask.to(q.dtype) if mem_bias_mask is not None else memory_mask
        )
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
            if mem_bias_mask is not None:
                bias = bias + mem_bias_mask.to(q.dtype)
            elif memory_mask is not None:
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


def apply_k4_sequence_tail(
    model: Any,
    h: torch.Tensor,
    *,
    toks: torch.Tensor,
    aux: torch.Tensor,
    audio_ctx: torch.Tensor | None,
    b_ctx_mem: torch.Tensor | None,
    valid_mask: torch.Tensor | None,
    motif_cand_feats: torch.Tensor | None,
    motif_cand_targets: torch.Tensor | None,
    motif_cand_valid: torch.Tensor | None,
) -> torch.Tensor:
    """Apply MotifV3 pointer copy, causal song memory, and primary K4 head."""
    b, seq_len, _, _ = h.shape
    copy_delta: torch.Tensor | None = None
    if model.motif_v3_head is not None and motif_cand_feats is not None:
        k_cap = int(motif_cand_feats.shape[2])
        cand_dim = int(motif_cand_feats.shape[-1])
        cand_perm = model.cand_k4_perm[:, :cand_dim]
        cf_streams = (
            motif_cand_feats[..., cand_perm]
            .permute(0, 3, 1, 2, 4)
            .reshape(b * 4, seq_len, k_cap, cand_dim)
        )
        ct_streams = (
            motif_cand_targets[..., model.cand_target_k4_perm]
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
        h_flat = h.permute(0, 2, 1, 3).reshape(b * 4, seq_len, model.stream_dim)
        h_v3, folded_cd = model.motif_v3_head(
            h_flat,
            cf_streams,
            ct_streams,
            cv_streams,
            k4_fold_table=model.k4_cls_table,
        )
        h = h_v3.view(b, 4, seq_len, model.stream_dim).permute(0, 2, 1, 3)
        if (
            model.use_motif_v3_pointer_copy
            and motif_cand_targets is not None
            and k_cap > 0
        ):
            copy_delta = folded_cd

    if model.causal_song_memory_head is not None:
        aud_for_mem = model._build_mem_audio(
            aux, audio_ctx=audio_ctx, b_ctx_mem=b_ctx_mem, seq_len=seq_len
        )
        h_inv = h.mean(dim=-2)
        h_mem, mem_copy_delta, _ = model.causal_song_memory_head(
            h_inv, aud_for_mem, toks, valid_mask=valid_mask
        )
        h = h + (h_mem - h_inv).unsqueeze(-2)
        copy_delta = (
            mem_copy_delta if copy_delta is None else (copy_delta + mem_copy_delta)
        )

    logits = model.heads[0](h).float()
    if copy_delta is not None:
        logits = logits + copy_delta
    return logits


__all__ = ["K4ItgptCrossBlock", "K4ItgptSelfBlock", "apply_k4_sequence_tail"]
