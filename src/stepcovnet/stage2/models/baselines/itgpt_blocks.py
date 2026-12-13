"""Bucketed auxiliary encoder, FiLM conditioning, and self-attention transformer block."""

from __future__ import annotations

import math
from typing import Any

import torch
from torch import nn

from stepcovnet.stage1.models.baselines import transformer as itgpt_tx
from stepcovnet.stage2.models import common
from stepcovnet.stage2.models.baselines import itgpt_attention

_RHYTHM_BUCKET_BOUNDARIES: tuple[float, ...] = (
    0.13,
    0.17,
    0.26,
    0.34,
    0.51,
    0.76,
    1.01,
    2.01,
    4.01,
    8.01,
    16.01,
    32.01,
)


class _BucketedAuxEncoder(nn.Module):
    """Reference ITGPT rhythm-bucket AuxEncoder (``sym.py``) with optional extra dims.

    Bucketizes ``[delta_beat_prev, delta_beat_next]`` into 13 musical duration
    bins (16ths, triplets, 8ths, dotted-8ths, quarters, halfs, bars), embeds
    each bin, and mixes them into ``d_model``. Any additional scalar side
    features beyond the first two columns (e.g., causal hold state or
    difficulty) are projected and added residually.

    Attributes:
        boundaries: Registered float32 buffer of 12 bucket boundary thresholds.

    Args:
        aux_dim: Total per-step scalar auxiliary feature dimension (``>= 1``).
        d_model: Output embedding dimension.
        dropout: Dropout rate inside the mixing MLP.
    """

    boundaries: torch.Tensor

    def __init__(self, aux_dim: int, d_model: int, dropout: float = 0.1) -> None:
        super().__init__()
        self.aux_dim = int(aux_dim)
        self.d_model = int(d_model)
        self.register_buffer(
            "boundaries",
            torch.tensor(_RHYTHM_BUCKET_BOUNDARIES, dtype=torch.float32),
        )
        n_buckets = len(_RHYTHM_BUCKET_BOUNDARIES) + 1
        self.last_bucket_emb = nn.Embedding(n_buckets, self.d_model)
        self.next_bucket_emb = nn.Embedding(n_buckets, self.d_model)
        self.mix = nn.Sequential(
            nn.Linear(2 * self.d_model, self.d_model),
            nn.GELU(),
            nn.Dropout(float(dropout)),
            nn.Linear(self.d_model, self.d_model),
        )
        for layer in self.mix:
            common._init_module(layer)
        self.extra_proj: nn.Linear | None = (
            nn.Linear(self.aux_dim - 2, self.d_model) if self.aux_dim > 2 else None
        )
        if self.extra_proj is not None:
            common._init_module(self.extra_proj)

    def forward(self, aux: torch.Tensor) -> torch.Tensor:
        """Encode ``(..., aux_dim)`` rhythm and side features into ``(..., d_model)``.

        Args:
            aux: Auxiliary tensor with ``aux[..., 0] = delta_beat_prev`` and
                ``aux[..., 1] = delta_beat_next``.

        Returns:
            Mixed auxiliary embedding of shape ``(..., d_model)``.
        """
        aux_f = aux.float()
        last_idx = torch.bucketize(aux_f[..., 0].contiguous(), self.boundaries)
        last_emb = self.last_bucket_emb(last_idx)
        if self.aux_dim > 1:
            next_idx = torch.bucketize(aux_f[..., 1].contiguous(), self.boundaries)
            next_emb = self.next_bucket_emb(next_idx)
        else:
            next_emb = self.next_bucket_emb(torch.zeros_like(last_idx))
        out = self.mix(torch.cat([last_emb, next_emb], dim=-1))
        if self.extra_proj is not None:
            out = out + self.extra_proj(aux_f[..., 2:].to(out.dtype))
        return out


class _FiLMLayer(nn.Module):
    """Pervasive Feature-wise Linear Modulation ``(1 + scale) * x + shift``.

    Args:
        d_model: Feature dimension of modulated hidden states.
    """

    def __init__(self, d_model: int) -> None:
        super().__init__()
        self.proj = nn.Linear(d_model, d_model * 2)
        nn.init.zeros_(self.proj.weight)
        nn.init.zeros_(self.proj.bias)

    def forward(self, x: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        """Modulate ``x`` using condition tensor ``cond`` of identical shape.

        Args:
            x: Input hidden tensor ``(..., d_model)``.
            cond: Conditioning tensor ``(..., d_model)``.

        Returns:
            FiLM-modulated tensor of the same shape as ``x``.
        """
        scale, shift = self.proj(cond).chunk(2, dim=-1)
        return x * (1.0 + scale) + shift


class _FiLMTransformerBlock(nn.Module):
    """Pre-norm Transformer block with T5 relative position bias and optional dual FiLM.

    Matches ``SelfAttentionBlock`` in ``miguelomalley/ITGPT/sym.py``: applies
    signed logarithmic relative position bias (``num_buckets=32``) per head and
    optional FiLM modulation before both attention and FFN normalization.

    Args:
        d_model: Model hidden dimension.
        n_heads: Number of attention heads.
        dropout: Attention and residual dropout probability.
        is_causal: When True, apply causal self-attention masking.
        use_film: When True, apply FiLM conditioning before attn and FFN norms.
        max_len: Maximum relative distance for T5 bucket scaling.
        num_buckets: Number of unsigned relative distance buckets (paper: ``32``).
    """

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        dropout: float,
        *,
        is_causal: bool,
        use_film: bool = True,
        max_len: int = 2048,
        num_buckets: int = 32,
    ) -> None:
        super().__init__()
        self.d_model = int(d_model)
        self.n_heads = int(n_heads)
        self.head_dim = self.d_model // self.n_heads
        self.dropout = float(dropout)
        self.is_causal = bool(is_causal)
        self.use_film = bool(use_film)
        self.max_distance = int(max_len)
        self.num_buckets = int(num_buckets)

        self.norm1 = nn.LayerNorm(self.d_model)
        self.film1: _FiLMLayer | None = (
            _FiLMLayer(self.d_model) if self.use_film else None
        )
        self.film2: _FiLMLayer | None = (
            _FiLMLayer(self.d_model) if self.use_film else None
        )
        self.rel_pos_bias = nn.Embedding(2 * self.num_buckets, self.n_heads)
        self.q_proj = nn.Linear(self.d_model, self.d_model)
        self.k_proj = nn.Linear(self.d_model, self.d_model)
        self.v_proj = nn.Linear(self.d_model, self.d_model)
        self.out_proj = nn.Linear(self.d_model, self.d_model)
        self.drop1 = nn.Dropout(self.dropout)
        self.norm2 = nn.LayerNorm(self.d_model)
        self.ffn = itgpt_tx.ItgptFFN(self.d_model, self.dropout)
        self._pos_cache: dict[
            tuple[int, str], tuple[torch.Tensor, torch.Tensor | None]
        ] = {}
        for layer in (self.q_proj, self.k_proj, self.v_proj, self.out_proj):
            common._init_module(layer)

    def _relative_position_bucket(self, rel_pos: torch.Tensor) -> torch.Tensor:
        """Map signed relative offsets ``j - i`` to T5 logarithmic bucket IDs.

        Args:
            rel_pos: Integer offset matrix ``(L, L)``.

        Returns:
            Bucket index matrix ``(L, L)`` in ``[0, 2 * num_buckets)``.
        """
        sign = (rel_pos < 0).to(torch.long)
        n = torch.abs(rel_pos)
        max_exact = self.num_buckets // 2
        is_small = n < max_exact
        log_denom = math.log(max(2.0, float(self.max_distance) / float(max_exact)))
        n_clamped = torch.clamp(n.float(), min=1.0)
        val_if_large = max_exact + (
            (torch.log(n_clamped / float(max_exact)) / log_denom)
            * float(self.num_buckets - max_exact)
        ).to(torch.long)
        val_if_large = torch.clamp(val_if_large, max=self.num_buckets - 1)
        buckets = torch.where(is_small, n, val_if_large)
        return buckets * 2 + sign

    def forward(
        self,
        x: torch.Tensor,
        cond: torch.Tensor | None = None,
        *,
        valid_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Apply T5 relative-bias self-attention + FFN with optional dual FiLM.

        Args:
            x: Hidden sequence ``(B, L, d_model)``.
            cond: Optional auxiliary FiLM condition ``(B, L, d_model)``.
            valid_mask: Optional boolean mask ``(B, L)`` where ``True`` marks
                valid (non-padded) key positions.

        Returns:
            Updated hidden sequence ``(B, L, d_model)``.
        """
        b, seq_len, _ = x.shape
        h_in = (
            self.film1(x, cond) if (self.film1 is not None and cond is not None) else x
        )
        h = self.norm1(h_in)
        q = self.q_proj(h).view(b, seq_len, self.n_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(h).view(b, seq_len, self.n_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(h).view(b, seq_len, self.n_heads, self.head_dim).transpose(1, 2)

        pos_len = int(seq_len)
        cache_key = (pos_len, str(x.device))
        cached = (
            None if torch.compiler.is_compiling() else self._pos_cache.get(cache_key)
        )
        if cached is None:
            if torch.compiler.is_compiling():
                pos = torch.arange(pos_len, device=x.device)
                rel_pos = pos[None, :] - pos[:, None]
                buckets = self._relative_position_bucket(rel_pos)
                causal_mask = (
                    torch.triu(
                        torch.ones(
                            (pos_len, pos_len), device=x.device, dtype=torch.bool
                        ),
                        diagonal=1,
                    ).view(1, 1, pos_len, pos_len)
                    if self.is_causal
                    else None
                )
            else:
                # Exit outer inference_mode() so cached index/mask tensors never
                # crash subsequent eager backward passes after val epochs.
                with torch.inference_mode(False), torch.no_grad():
                    pos = torch.arange(pos_len, device=x.device)
                    rel_pos = pos[None, :] - pos[:, None]
                    buckets = self._relative_position_bucket(rel_pos)
                    causal_mask = (
                        torch.triu(
                            torch.ones(
                                (pos_len, pos_len), device=x.device, dtype=torch.bool
                            ),
                            diagonal=1,
                        ).view(1, 1, pos_len, pos_len)
                        if self.is_causal
                        else None
                    )
                if len(self._pos_cache) >= 2:
                    self._pos_cache.clear()
                self._pos_cache[cache_key] = (buckets, causal_mask)
        else:
            buckets, causal_mask = cached
        # (1, n_heads, L, L) additive relative bias in query dtype.
        attn_bias = self.rel_pos_bias(buckets).permute(2, 0, 1).unsqueeze(0).to(q.dtype)

        if causal_mask is not None:
            attn_bias = attn_bias.masked_fill(causal_mask, -1e4)

        if valid_mask is not None:
            pad_mask = ~valid_mask.to(torch.bool)
            attn_bias = attn_bias.masked_fill(pad_mask[:, None, None, :], -1e4)

        drop_p = self.dropout if self.training else 0.0
        attn_out = itgpt_attention._tpu_or_sdpa_attention(
            q,
            k,
            v,
            attn_mask=attn_bias,
            dropout_p=drop_p,
            training=self.training,
        )
        merged = attn_out.transpose(1, 2).contiguous().view(b, seq_len, self.d_model)
        x = x + self.drop1(self.out_proj(merged))
        h_ff = (
            self.film2(x, cond) if (self.film2 is not None and cond is not None) else x
        )
        return x + self.ffn(self.norm2(h_ff))

    def init_static_kv(
        self,
        batch_size: int,
        max_cache_len: int,
        *,
        device: torch.device,
        dtype: torch.dtype,
    ) -> dict[str, Any]:
        """Allocate fixed-shape KV ring buffers for graph-capturable stepping."""
        kv = common.allocate_static_kv_cache(
            max(1, int(batch_size)),
            self.n_heads,
            max_cache_len,
            self.head_dim,
            device=device,
            dtype=dtype,
        )
        return {
            "static": True,
            "k_buf": kv["k"],
            "v_buf": kv["v"],
            "step_of_slot": kv["step_of_slot"],
        }

    def forward_step(
        self,
        x_step: torch.Tensor,
        cond_step: torch.Tensor | None = None,
        kv_cache: tuple[torch.Tensor, torch.Tensor] | dict[str, Any] | None = None,
        *,
        pos_idx: int | torch.Tensor = 0,
        max_cache_len: int | None = None,
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor] | dict[str, Any]]:
        """Run one causal incremental step with cached K/V tensors."""
        b = int(x_step.shape[0])
        h_in = (
            self.film1(x_step, cond_step)
            if (self.film1 is not None and cond_step is not None)
            else x_step
        )
        h = self.norm1(h_in)
        q = self.q_proj(h).view(b, 1, self.n_heads, self.head_dim).transpose(1, 2)
        k_new = self.k_proj(h).view(b, 1, self.n_heads, self.head_dim).transpose(1, 2)
        v_new = self.v_proj(h).view(b, 1, self.n_heads, self.head_dim).transpose(1, 2)
        if isinstance(kv_cache, dict) and kv_cache.get("static", False):
            k_buf = kv_cache["k_buf"]
            v_buf = kv_cache["v_buf"]
            step_of_slot = kv_cache["step_of_slot"]
            cap = int(k_buf.shape[2])
            step_t = (
                pos_idx
                if isinstance(pos_idx, torch.Tensor)
                else torch.tensor(int(pos_idx), device=x_step.device, dtype=torch.long)
            )
            slot = torch.remainder(step_t, cap).reshape(1)
            k_buf.index_copy_(2, slot, k_new.to(k_buf.dtype))
            v_buf.index_copy_(2, slot, v_new.to(v_buf.dtype))
            step_of_slot.index_copy_(0, slot, step_t.reshape(1))
            valid_slot = step_of_slot >= 0
            rel_pos = torch.where(
                valid_slot, step_of_slot - step_t, torch.zeros_like(step_of_slot)
            ).unsqueeze(0)
            buckets = self._relative_position_bucket(rel_pos)
            attn_bias = (
                self.rel_pos_bias(buckets)
                .permute(2, 0, 1)
                .unsqueeze(0)
                .to(q.dtype)
                .masked_fill(~valid_slot.view(1, 1, 1, cap), -1e4)
            )
            attn_out = itgpt_attention._tpu_or_sdpa_attention(
                q,
                k_buf.to(q.dtype),
                v_buf.to(q.dtype),
                attn_mask=attn_bias,
                dropout_p=0.0,
                training=False,
            )
            next_cache: tuple[torch.Tensor, torch.Tensor] | dict[str, Any] = kv_cache
        else:
            if isinstance(kv_cache, tuple):
                k = torch.cat([kv_cache[0], k_new], dim=2)
                v = torch.cat([kv_cache[1], v_new], dim=2)
            else:
                k, v = k_new, v_new
            if max_cache_len is not None and int(k.shape[2]) > int(max_cache_len):
                keep_n = int(max_cache_len)
                k = k[:, :, -keep_n:, :]
                v = v[:, :, -keep_n:, :]
            kv_len = int(k.shape[2])
            rel_pos = (
                torch.arange(kv_len, device=x_step.device) - (kv_len - 1)
            ).unsqueeze(0)
            buckets = self._relative_position_bucket(rel_pos)
            attn_bias = (
                self.rel_pos_bias(buckets).permute(2, 0, 1).unsqueeze(0).to(q.dtype)
            )
            attn_out = itgpt_attention._tpu_or_sdpa_attention(
                q, k, v, attn_mask=attn_bias, dropout_p=0.0, training=False
            )
            next_cache = (k, v)
        merged = attn_out.transpose(1, 2).contiguous().view(b, 1, self.d_model)
        x = x_step + self.drop1(self.out_proj(merged))
        h_ff = (
            self.film2(x, cond_step)
            if (self.film2 is not None and cond_step is not None)
            else x
        )
        return x + self.ffn(self.norm2(h_ff)), next_cache
