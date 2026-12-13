"""SDPA attention helper, T5 relative position bias, and cross-attention block."""

from __future__ import annotations

import math

import torch
from torch import nn
from torch.nn import functional as nn_func

from stepcovnet import runtime
from stepcovnet.selection.models import common
from stepcovnet.stage1.models.baselines import transformer as itgpt_tx


def _tpu_or_sdpa_attention(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    *,
    attn_mask: torch.Tensor | None,
    dropout_p: float,
    training: bool,
    is_causal: bool = False,
    mask_is_invalid: bool = False,
) -> torch.Tensor:
    """Compute scaled dot-product attention with a TPU-friendly matmul path.

    Args:
        q: Query tensor ``(B, H, S, D)``.
        k: Key tensor ``(B, H, T, D)``.
        v: Value tensor ``(B, H, T, D)``.
        attn_mask: Optional boolean keep-mask (or invalid-mask when
            ``mask_is_invalid`` is True) or additive float bias.
        dropout_p: Attention dropout probability when ``training`` is True.
        training: Whether the module is in training mode.
        is_causal: Use causal lower-triangular masking when ``attn_mask`` is None.
        mask_is_invalid: When True and ``attn_mask`` is boolean, treat ``True``
            entries as masked-out positions (avoids repeated ``~attn_mask``).

    Returns:
        Attention output tensor ``(B, H, S, D)``.
    """
    eff_drop = float(dropout_p) if training else 0.0
    if not runtime.is_tpu_device(q.device):
        eff_mask = (
            ~attn_mask
            if (
                attn_mask is not None
                and mask_is_invalid
                and attn_mask.dtype == torch.bool
            )
            else attn_mask
        )
        head_dim = int(q.shape[-1])
        # CUDA Flash/MemEfficient SDPA rejects head_dim not divisible by 8 (e.g. d=20
        # in 320d K4 streams) and silently falls back to slow O(L^2) MATH attention.
        if (
            q.device.type == "cuda"
            and q.dtype in (torch.float16, torch.bfloat16)
            and (head_dim % 8) != 0
            and int(k.shape[-1]) == head_dim
            and int(v.shape[-1]) == head_dim
        ):
            pad_d = 8 - (head_dim % 8)
            out_pad = nn_func.scaled_dot_product_attention(
                nn_func.pad(q, (0, pad_d)),
                nn_func.pad(k, (0, pad_d)),
                nn_func.pad(v, (0, pad_d)),
                attn_mask=eff_mask,
                dropout_p=eff_drop,
                is_causal=bool(is_causal and eff_mask is None),
                scale=1.0 / math.sqrt(float(head_dim)),
            )
            return out_pad[..., :head_dim]
        return nn_func.scaled_dot_product_attention(
            q,
            k,
            v,
            attn_mask=eff_mask,
            dropout_p=eff_drop,
            is_causal=bool(is_causal and eff_mask is None),
        )
    scale = 1.0 / math.sqrt(float(q.shape[-1]))
    scores = torch.matmul(q * scale, k.transpose(-2, -1))
    if attn_mask is not None:
        if attn_mask.dtype == torch.bool:
            inv_mask = attn_mask if mask_is_invalid else ~attn_mask
            scores = scores.masked_fill(inv_mask, -1e4)
        else:
            scores = scores + attn_mask.to(scores.dtype)
    elif is_causal:
        q_len = int(q.shape[-2])
        k_len = int(k.shape[-2])
        q_pos = torch.arange(q_len, device=q.device)
        k_pos = torch.arange(k_len, device=q.device)
        keep = (q_pos[:, None] >= k_pos[None, :]).view(1, 1, q_len, k_len)
        scores = scores.masked_fill(~keep, -1e4)
    probs = nn_func.softmax(scores.float(), dim=-1).to(q.dtype)
    if eff_drop > 0.0:
        probs = nn_func.dropout(probs, p=eff_drop, training=True)
    return torch.matmul(probs, v)


def static_kv_step_attention(
    q: torch.Tensor,
    k_new: torch.Tensor,
    v_new: torch.Tensor,
    kv_cache: dict[str, torch.Tensor],
    *,
    pos_idx: int | torch.Tensor,
    dropout_p: float,
    training: bool,
    slot_idx: torch.Tensor | None = None,
    valid_mask: torch.Tensor | None = None,
) -> torch.Tensor:
    """Update circular static KV buffers and compute single-step causal attention.

    Args:
        q: Query tensor ``(B, H, S, D)`` (with ``S == 1`` in single-step decode).
        k_new: New key tensor ``(B, H, 1, D)`` for ``pos_idx``.
        v_new: New value tensor ``(B, H, 1, D)`` for ``pos_idx``.
        kv_cache: Circular static cache dict containing ``k``, ``v``, and ``step_of_slot``.
        pos_idx: Current sequence step index (int or scalar CUDA tensor).
        dropout_p: Attention dropout probability when ``training`` is True.
        training: Whether the calling module is in training mode.
        slot_idx: Optional precomputed ``(pos_idx % cap).view(1)`` index tensor.
        valid_mask: Optional precomputed boolean mask ``(cap,)`` shared across layers.

    Returns:
        Attention output tensor ``(B, H, S, D)``.
    """
    k_buf = kv_cache["k"]
    v_buf = kv_cache["v"]
    step_of_slot = kv_cache["step_of_slot"]
    cap = int(k_buf.shape[-2])
    if (
        slot_idx is not None
        and valid_mask is not None
        and int(valid_mask.shape[-1]) == cap
    ):
        slot = slot_idx
        valid = valid_mask
    else:
        pos_t = (
            pos_idx.to(device=k_buf.device, dtype=torch.long)
            if isinstance(pos_idx, torch.Tensor)
            else torch.tensor(int(pos_idx), device=k_buf.device, dtype=torch.long)
        )
        slot = (pos_t % cap).view(1)
        step_of_slot.index_copy_(0, slot, pos_t.view(1))
        valid = (
            (step_of_slot >= 0)
            & (step_of_slot <= pos_t)
            & (step_of_slot > (pos_t - cap))
        )
    k_buf.index_copy_(2, slot, k_new.to(k_buf.dtype))
    v_buf.index_copy_(2, slot, v_new.to(v_buf.dtype))
    if (
        not training
        and q.device.type == "cuda"
        and int(q.shape[-2]) == 1
        and k_buf.dtype == q.dtype
    ):
        scale = 1.0 / math.sqrt(float(q.shape[-1]))
        scores = torch.matmul(q, k_buf.transpose(-2, -1)) * scale
        neg_inf = -65504.0 if scores.dtype == torch.float16 else -1e9
        scores = scores.masked_fill(~valid.view(1, 1, 1, cap), neg_inf)
        probs = nn_func.softmax(scores.float(), dim=-1).to(q.dtype)
        return torch.matmul(probs, v_buf)
    return _tpu_or_sdpa_attention(
        q,
        k_buf.to(q.dtype),
        v_buf.to(q.dtype),
        attn_mask=valid.view(1, 1, 1, cap),
        dropout_p=dropout_p,
        training=training,
    )


def _t5_relative_position_bucket(
    rel_pos: torch.Tensor,
    *,
    num_buckets: int,
    max_distance: int,
) -> torch.Tensor:
    """Map signed relative offsets ``j - i`` to T5 logarithmic bucket IDs.

    Args:
        rel_pos: Integer offset matrix ``(S, T)``.
        num_buckets: Number of unsigned distance buckets.
        max_distance: Maximum distance for logarithmic scaling.

    Returns:
        Bucket index matrix ``(S, T)`` in ``[0, 2 * num_buckets)``.
    """
    sign = (rel_pos < 0).to(torch.long)
    n = torch.abs(rel_pos)
    max_exact = num_buckets // 2
    is_small = n < max_exact
    log_denom = math.log(max(2.0, float(max_distance) / float(max_exact)))
    n_clamped = torch.clamp(n.float(), min=1.0)
    val_if_large = max_exact + (
        (torch.log(n_clamped / float(max_exact)) / log_denom)
        * float(num_buckets - max_exact)
    ).to(torch.long)
    val_if_large = torch.clamp(val_if_large, max=num_buckets - 1)
    buckets = torch.where(is_small, n, val_if_large)
    return buckets * 2 + sign


class _CrossAttentionBlock(nn.Module):
    """Pre-norm multi-head cross-attention block (step queries -> audio K/V).

    Args:
        d_model: Model hidden dimension.
        n_heads: Number of attention heads.
        dropout: Attention and residual dropout probability.
        use_rel_pos_bias: When True, add T5 relative position bias ``j - i`` so
            step ``t`` has an explicit inductive bias toward ``audio_ctx[t]``
            and nearby steps.
        max_len: Maximum relative distance for T5 bucket scaling.
        num_buckets: Number of unsigned relative distance buckets (``32``).
    """

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        dropout: float,
        *,
        use_rel_pos_bias: bool = False,
        max_len: int = 2048,
        num_buckets: int = 32,
    ) -> None:
        super().__init__()
        self.d_model = int(d_model)
        self.n_heads = int(n_heads)
        self.head_dim = self.d_model // self.n_heads
        self.dropout = float(dropout)
        self.use_rel_pos_bias = bool(use_rel_pos_bias)
        self.max_distance = int(max_len)
        self.num_buckets = int(num_buckets)

        self.norm_q = nn.LayerNorm(self.d_model)
        self.norm_kv = nn.LayerNorm(self.d_model)
        self.q_proj = nn.Linear(self.d_model, self.d_model)
        self.k_proj = nn.Linear(self.d_model, self.d_model)
        self.v_proj = nn.Linear(self.d_model, self.d_model)
        self.out_proj = nn.Linear(self.d_model, self.d_model)
        self.rel_pos_bias: nn.Embedding | None = (
            nn.Embedding(2 * self.num_buckets, self.n_heads)
            if self.use_rel_pos_bias
            else None
        )
        self.drop = nn.Dropout(self.dropout)
        self.norm_ffn = nn.LayerNorm(self.d_model)
        self.ffn = itgpt_tx.ItgptFFN(self.d_model, self.dropout)
        self._pos_cache: dict[tuple[int, int, str], torch.Tensor] = {}
        for layer in (self.q_proj, self.k_proj, self.v_proj, self.out_proj):
            common._init_module(layer)

    def forward(
        self,
        queries: torch.Tensor,
        memory: torch.Tensor,
        *,
        memory_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Attend from ``queries`` ``(B, S, D)`` into ``memory`` ``(B, T, D)``.

        Args:
            queries: Decoder query sequence ``(B, S, D)``.
            memory: Encoded audio key/value sequence ``(B, T, D)``.
            memory_mask: Optional boolean attention mask ``(B, 1, 1, T)`` where
                ``True`` marks valid (non-padded) memory positions.

        Returns:
            Updated decoder sequence ``(B, S, D)``.
        """
        b, q_len, _ = queries.shape
        kv_len = int(memory.shape[1])
        qn = self.norm_q(queries)
        kvn = self.norm_kv(memory)
        q = self.q_proj(qn).view(b, q_len, self.n_heads, self.head_dim).transpose(1, 2)
        k = (
            self.k_proj(kvn)
            .view(b, kv_len, self.n_heads, self.head_dim)
            .transpose(1, 2)
        )
        v = (
            self.v_proj(kvn)
            .view(b, kv_len, self.n_heads, self.head_dim)
            .transpose(1, 2)
        )

        attn_mask: torch.Tensor | None = memory_mask
        if self.rel_pos_bias is not None:
            cache_key = (int(q_len), int(kv_len), str(queries.device))
            buckets = (
                None
                if torch.compiler.is_compiling()
                else self._pos_cache.get(cache_key)
            )
            if buckets is None:
                if torch.compiler.is_compiling():
                    q_pos = torch.arange(q_len, device=queries.device)
                    k_pos = torch.arange(kv_len, device=memory.device)
                    rel_pos = k_pos[None, :] - q_pos[:, None]
                    buckets = _t5_relative_position_bucket(
                        rel_pos,
                        num_buckets=self.num_buckets,
                        max_distance=self.max_distance,
                    )
                else:
                    # Exit outer inference_mode() so cached index tensors never
                    # crash subsequent eager backward passes after val epochs.
                    with torch.inference_mode(False), torch.no_grad():
                        q_pos = torch.arange(q_len, device=queries.device)
                        k_pos = torch.arange(kv_len, device=memory.device)
                        rel_pos = k_pos[None, :] - q_pos[:, None]
                        buckets = _t5_relative_position_bucket(
                            rel_pos,
                            num_buckets=self.num_buckets,
                            max_distance=self.max_distance,
                        )
                    if len(self._pos_cache) >= 2:
                        self._pos_cache.clear()
                    self._pos_cache[cache_key] = buckets
            bias = self.rel_pos_bias(buckets).permute(2, 0, 1).unsqueeze(0).to(q.dtype)
            if memory_mask is not None:
                pad_mask = ~memory_mask.to(torch.bool)
                bias = bias.masked_fill(pad_mask, -1e4)
            attn_mask = bias

        drop_p = self.dropout if self.training else 0.0
        attn_out = _tpu_or_sdpa_attention(
            q,
            k,
            v,
            attn_mask=attn_mask,
            dropout_p=drop_p,
            training=self.training,
        )
        merged = attn_out.transpose(1, 2).contiguous().view(b, q_len, self.d_model)
        x = queries + self.drop(self.out_proj(merged))
        return x + self.ffn(self.norm_ffn(x))

    def precompute_kv(self, memory: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Precompute normalized K/V projections for encoded audio memory."""
        b, kv_len, _ = memory.shape
        kvn = self.norm_kv(memory)
        k = (
            self.k_proj(kvn)
            .view(b, kv_len, self.n_heads, self.head_dim)
            .transpose(1, 2)
        )
        v = (
            self.v_proj(kvn)
            .view(b, kv_len, self.n_heads, self.head_dim)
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
    ) -> torch.Tensor | None:
        """Precompute dense ``(H, max_q_len - 1 + kv_len)`` T5 relative-bias table."""
        if self.rel_pos_bias is None or kv_len <= 0 or max_q_len <= 0:
            return None
        d_vals = torch.arange(-(int(max_q_len) - 1), int(kv_len), device=device)
        buckets = _t5_relative_position_bucket(
            d_vals, num_buckets=self.num_buckets, max_distance=self.max_distance
        )
        return self.rel_pos_bias(buckets).t().to(dtype).contiguous()

    def forward_step(
        self,
        query_step: torch.Tensor,
        cached_kv: tuple[torch.Tensor, torch.Tensor],
        *,
        pos_idx: int | torch.Tensor,
        memory_mask: torch.Tensor | None = None,
        rel_bias_table: torch.Tensor | None = None,
        k_arange: torch.Tensor | None = None,
        max_q_len: int | None = None,
    ) -> torch.Tensor:
        """Attend one decoder step into precomputed audio K/V tensors."""
        b = int(query_step.shape[0])
        k, v = cached_kv
        kv_len = int(k.shape[2])
        qn = self.norm_q(query_step)
        q = self.q_proj(qn).view(b, 1, self.n_heads, self.head_dim).transpose(1, 2)
        attn_mask: torch.Tensor | None = memory_mask
        if (
            rel_bias_table is not None
            and k_arange is not None
            and max_q_len is not None
        ):
            pos_t = (
                pos_idx
                if isinstance(pos_idx, torch.Tensor)
                else torch.tensor(int(pos_idx), device=k.device, dtype=torch.long)
            )
            idx = (int(max_q_len) - 1 - pos_t.clamp(0, int(max_q_len) - 1)) + k_arange
            bias = (
                rel_bias_table.index_select(1, idx)
                .view(1, self.n_heads, 1, kv_len)
                .to(q.dtype)
            )
            if memory_mask is not None:
                bias = bias.masked_fill(~memory_mask.to(torch.bool), -1e4)
            attn_mask = bias
        elif self.rel_pos_bias is not None:
            k_pos = torch.arange(kv_len, device=query_step.device)
            rel_pos = k_pos[None, :] - int(pos_idx)
            buckets = _t5_relative_position_bucket(
                rel_pos,
                num_buckets=self.num_buckets,
                max_distance=self.max_distance,
            )
            bias = self.rel_pos_bias(buckets).permute(2, 0, 1).unsqueeze(0).to(q.dtype)
            if memory_mask is not None:
                pad_mask = ~memory_mask.to(torch.bool)
                bias = bias.masked_fill(pad_mask, -1e4)
            attn_mask = bias
        attn_out = _tpu_or_sdpa_attention(
            q, k, v, attn_mask=attn_mask, dropout_p=0.0, training=False
        )
        merged = attn_out.transpose(1, 2).contiguous().view(b, 1, self.d_model)
        x = query_step + self.drop(self.out_proj(merged))
        return x + self.ffn(self.norm_ffn(x))
