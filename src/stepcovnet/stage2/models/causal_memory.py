"""Full-song causal history memory attention head for Stage-2 selection."""

from __future__ import annotations

import math
from typing import Any

import torch
from torch import nn
from torch.nn import functional as nn_func

from stepcovnet.stage2 import constants
from stepcovnet.stage2.models import common


class FullSongCausalMemoryHead(nn.Module):
    """Strictly causal full-song memory attention with K4 pointer-copy logit bias.

    Attends causally over all strictly prior steps ``j <= t - 1`` plus a learned
    null/no-copy slot (``t = 0`` attends only to null and emits zero copy bias):
      - Query ``q_t`` from ``[hidden_t, audio_rhythm_t]``
      - Key ``k_j`` from ``[audio_rhythm_j, k4_canon_emb(arrow_j)]``
      - Value ``v_j`` from ``[hidden_j, k4_canon_emb(arrow_j)]``

    Arrow embeddings map 256 arrow classes through their Klein-4 orbit
    representative so keys, values, and attention scores are Klein-4 invariant,
    while batched dense ``bmm`` with one-hot ``arrow_j`` projects pointer-copy
    weights onto ``256`` classes cleanly for XLA/TPU and ``torch.compile``
    without scatter atomics. Supports both full-sequence training/eval and
    incremental ``L=1`` KV-cache decoding for recurrent models (DDC).

    Attributes:
        k4_canon_table: Non-persistent buffer mapping ``0..257`` to Klein-4
            orbit-canonical IDs.

    Args:
        hidden_dim: Decoder hidden dimension.
        audio_rhythm_dim: Non-autoregressive per-step audio+rhythm feature width.
        mem_dim: Attention projection width (default ``64``).
        n_heads: Attention head count (automatically clamped/divided into
            ``mem_dim``).
        dropout: Attention context dropout probability.
    """

    k4_canon_table: torch.Tensor

    def __init__(
        self,
        *,
        hidden_dim: int,
        audio_rhythm_dim: int,
        mem_dim: int = 64,
        n_heads: int = 4,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.hidden_dim = int(hidden_dim)
        self.audio_rhythm_dim = max(1, int(audio_rhythm_dim))
        self.mem_dim = max(8, int(mem_dim))

        heads = max(1, min(int(n_heads), self.mem_dim))
        while self.mem_dim % heads != 0:
            heads -= 1
        self.n_heads = heads
        self.head_dim = self.mem_dim // self.n_heads

        canon = torch.arange(constants.VOCAB_SIZE, dtype=torch.long)
        for c in range(constants.N_ARROW_CLASSES):
            canon[c] = min(
                int(constants.MIRROR_TABLES[m, c]) for m in constants.MIRROR_MODES
            )
        self.register_buffer("k4_canon_table", canon, persistent=False)

        self.arrow_emb = nn.Embedding(constants.VOCAB_SIZE, self.mem_dim)
        nn.init.normal_(self.arrow_emb.weight, std=0.02)

        q_dim = self.hidden_dim + self.audio_rhythm_dim
        k_dim = self.audio_rhythm_dim + self.mem_dim
        v_dim = self.hidden_dim + self.mem_dim

        self.q_norm = nn.LayerNorm(q_dim)
        self.k_norm = nn.LayerNorm(k_dim)
        self.v_norm = nn.LayerNorm(v_dim)
        self.q_proj = nn.Linear(q_dim, self.mem_dim)
        self.k_proj = nn.Linear(k_dim, self.mem_dim)
        self.v_proj = nn.Linear(v_dim, self.mem_dim)
        self.null_k = nn.Parameter(
            torch.randn(1, self.n_heads, 1, self.head_dim) * 0.02
        )
        self.null_v = nn.Parameter(
            torch.randn(1, self.n_heads, 1, self.head_dim) * 0.02
        )
        self.out_proj = nn.Linear(self.mem_dim, self.hidden_dim)
        self.out_drop = nn.Dropout(float(dropout))
        self.out_norm = nn.LayerNorm(self.hidden_dim)
        attn_gate = nn.Linear(q_dim, self.hidden_dim)
        for layer in (self.q_proj, self.k_proj, self.v_proj, self.out_proj):
            common._init_module(layer)
        nn.init.zeros_(attn_gate.weight)
        nn.init.zeros_(attn_gate.bias)
        self.attn_gate = attn_gate

        self.head_copy_logits = nn.Parameter(
            torch.zeros((self.n_heads,), dtype=torch.float32)
        )
        self.copy_scale = nn.Parameter(torch.tensor(0.5, dtype=torch.float32))
        copy_gate_proj = nn.Linear(self.hidden_dim, 1)
        nn.init.zeros_(copy_gate_proj.weight)
        nn.init.constant_(copy_gate_proj.bias, -1.0)
        self.copy_gate_proj = copy_gate_proj

    def _project_kv(
        self,
        h_past: torch.Tensor,
        aud_past: torch.Tensor,
        arrows: torch.Tensor,
        target_dtype: torch.dtype,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        b, n_k, _ = h_past.shape
        arr_emb = self.arrow_emb(self.k4_canon_table[arrows]).to(target_dtype)
        k_in = self.k_norm(torch.cat([aud_past.to(target_dtype), arr_emb], dim=-1))
        v_in = self.v_norm(torch.cat([h_past.to(target_dtype), arr_emb], dim=-1))
        k_proj = (
            self.k_proj(k_in).view(b, n_k, self.n_heads, self.head_dim).transpose(1, 2)
        )
        v_proj = (
            self.v_proj(v_in).view(b, n_k, self.n_heads, self.head_dim).transpose(1, 2)
        )
        return k_proj, v_proj

    def init_static_state(
        self,
        batch_size: int,
        max_steps: int,
        *,
        device: torch.device,
        dtype: torch.dtype,
    ) -> dict[str, Any]:
        """Allocate fixed-shape buffers for graph-capturable O(1)-alloc stepping."""
        b = max(1, int(batch_size))
        m_cap = max(1, int(max_steps))
        k_buf = torch.zeros(
            (b, self.n_heads, m_cap + 1, self.head_dim), device=device, dtype=dtype
        )
        v_buf = torch.zeros(
            (b, self.n_heads, m_cap + 1, self.head_dim), device=device, dtype=dtype
        )
        k_buf[:, :, 0:1].copy_(self.null_k.to(device=device, dtype=dtype))
        v_buf[:, :, 0:1].copy_(self.null_v.to(device=device, dtype=dtype))
        return {
            "static": True,
            "has_null_slot0": True,
            "prev_h": torch.zeros((b, 1, self.hidden_dim), device=device, dtype=dtype),
            "prev_aud": torch.zeros(
                (b, 1, self.audio_rhythm_dim), device=device, dtype=dtype
            ),
            "k_buf": k_buf,
            "v_buf": v_buf,
            "arrow_buf": torch.full(
                (b, m_cap),
                constants.N_ARROW_CLASSES,
                device=device,
                dtype=torch.long,
            ),
            "slots": torch.arange(m_cap + 1, device=device, dtype=torch.long),
        }

    def forward(
        self,
        h: torch.Tensor,
        aud_rhy: torch.Tensor,
        prev_tokens: torch.Tensor,
        *,
        valid_mask: torch.Tensor | None = None,
        memory_state: tuple[torch.Tensor, ...] | dict[str, Any] | None = None,
        query_last_only: bool = False,
        query_last_n: int | None = None,
        query_h: torch.Tensor | None = None,
        step_idx: int | torch.Tensor = 0,
    ) -> tuple[torch.Tensor, torch.Tensor, Any]:
        """Attend causally over past song steps and emit K4 pointer-copy logit bias.

        Args:
            h: Decoder hidden states ``(B, L, hidden_dim)``.
            aud_rhy: Non-autoregressive step audio+rhythm features
                ``(B, L, audio_rhythm_dim)``.
            prev_tokens: Shifted arrow token IDs ``(B, L)`` where
                ``prev_tokens[:, j + 1]`` holds ``arrow_j`` (or ``[[arrow_{t-1}]]``
                during ``L=1`` incremental decoding).
            valid_mask: Optional boolean validity mask ``(B, L)`` for padded
                sequence batches.
            memory_state: Optional cached KV tuple from the previous incremental
                step ``(prev_h, prev_aud, k_past, v_past, arrow_past)``.
            query_last_only: When ``True`` and ``L > 1``, compute queries and
                outputs strictly for the final step ``L - 1`` against keys/values
                from ``0 .. L - 2`` (avoids ``O(L^2)`` attention for step-window
                models such as DDCL).
            query_last_n: Optional trailing query step count ``K >= 1``; when
                set, computes strictly causal outputs for the trailing ``K``
                steps ``L - K .. L - 1`` in ``O(K * L)`` attention.
            query_h: Optional query hidden states ``(B, L_q, hidden_dim)`` to
                use in place of ``h[:, -L_q:, :]`` while keeping ``h[:, :-1]``
                as the historical key/value sequence.

        Returns:
            Tuple ``(h_out, copy_logit_delta, next_memory_state)`` with shapes
            ``(B, L_q, hidden_dim)``, ``(B, L_q, 256)``, and cache tuple, where
            ``L_q == 1`` if ``query_last_only=True``, ``min(L, query_last_n)`` if
            ``query_last_n`` is set, else ``L``.
        """
        if query_last_n is not None and int(query_last_n) < 1:
            raise ValueError(f"query_last_n must be >= 1, got {query_last_n}")
        if query_last_only and query_last_n is not None and int(query_last_n) != 1:
            raise ValueError("query_last_only=True conflicts with query_last_n != 1")
        eff_q_n = (
            1
            if query_last_only
            else (int(query_last_n) if query_last_n is not None else None)
        )
        if eff_q_n is not None and memory_state is not None:
            raise ValueError(
                "query_last_only/query_last_n cannot be combined with memory_state"
            )
        b, seq_len, _ = h.shape
        dtype = h.dtype
        if query_h is not None:
            q_len = int(query_h.shape[1])
            if eff_q_n is not None and q_len != min(seq_len, eff_q_n):
                raise ValueError(
                    f"query_h length {q_len} != expected {min(seq_len, eff_q_n)}"
                )
            h_q = query_h
            aud_q = aud_rhy[:, -q_len:, :]
        elif eff_q_n is not None and eff_q_n < seq_len:
            q_len = eff_q_n
            h_q = h[:, -q_len:, :]
            aud_q = aud_rhy[:, -q_len:, :]
        else:
            q_len = seq_len
            h_q = h
            aud_q = aud_rhy
        q_in = self.q_norm(torch.cat([h_q, aud_q.to(dtype)], dim=-1))
        q = (
            self.q_proj(q_in)
            .view(b, q_len, self.n_heads, self.head_dim)
            .transpose(1, 2)
        )
        scale = 1.0 / math.sqrt(float(self.head_dim))

        if isinstance(memory_state, dict) and memory_state.get("static", False):
            prev_h = memory_state["prev_h"]
            prev_aud = memory_state["prev_aud"]
            k_buf = memory_state["k_buf"]
            v_buf = memory_state["v_buf"]
            arrow_buf = memory_state["arrow_buf"]
            slots = memory_state["slots"]
            step_t = (
                step_idx
                if isinstance(step_idx, torch.Tensor)
                else torch.tensor(int(step_idx), device=h.device, dtype=torch.long)
            )
            cur_arrow = (
                prev_tokens[:, 0:1].to(torch.long).clamp(0, constants.VOCAB_SIZE - 1)
            )
            k_new, v_new = self._project_kv(prev_h, prev_aud, cur_arrow, dtype)
            if memory_state.get("has_null_slot0", False):
                m_cap_total = int(k_buf.shape[2])
                m_hist = int(arrow_buf.shape[1])
                write_k_slot = torch.clamp(step_t, min=1, max=m_cap_total - 1).reshape(
                    1
                )
                write_a_slot = torch.clamp(step_t - 1, min=0, max=m_hist - 1).reshape(1)
                k_buf.index_copy_(2, write_k_slot, k_new)
                v_buf.index_copy_(2, write_k_slot, v_new)
                arrow_buf.index_copy_(1, write_a_slot, cur_arrow)
                keep_full = (slots <= step_t).view(1, 1, 1, m_cap_total)
                scores = (
                    torch.matmul(q, k_buf.transpose(-2, -1)).float() * scale
                ).masked_fill(~keep_full, -1e9)
                alpha = torch.softmax(scores, dim=-1)
                ctx = (
                    torch.matmul(alpha.to(dtype), v_buf)
                    .transpose(1, 2)
                    .contiguous()
                    .view(b, q_len, self.mem_dim)
                )
                valid_hist = slots[1:] <= step_t
                m_cap = m_hist
            else:
                write_slot = torch.clamp(step_t - 1, min=0).reshape(1)
                k_buf.index_copy_(2, write_slot, k_new)
                v_buf.index_copy_(2, write_slot, v_new)
                arrow_buf.index_copy_(1, write_slot, cur_arrow)
                valid_hist = slots < step_t
                m_cap = int(k_buf.shape[2])
                keep_full = torch.cat(
                    [valid_hist.new_ones((1,), dtype=torch.bool), valid_hist], dim=0
                ).view(1, 1, 1, m_cap + 1)
                k_full = torch.cat(
                    [self.null_k.to(dtype).expand(b, -1, -1, -1), k_buf], dim=2
                )
                v_full = torch.cat(
                    [self.null_v.to(dtype).expand(b, -1, -1, -1), v_buf], dim=2
                )
                scores = (
                    torch.matmul(q, k_full.transpose(-2, -1)).float() * scale
                ).masked_fill(~keep_full, -1e9)
                alpha = torch.softmax(scores, dim=-1)
                ctx = (
                    torch.matmul(alpha.to(dtype), v_full)
                    .transpose(1, 2)
                    .contiguous()
                    .view(b, q_len, self.mem_dim)
                )
            attn_out = self.out_norm(self.out_drop(self.out_proj(ctx)))
            h_out = h_q + torch.sigmoid(self.attn_gate(q_in)) * attn_out
            hw = nn_func.softmax(self.head_copy_logits.float(), dim=0).view(
                1, self.n_heads, 1, 1
            )
            p_copy = (alpha[:, :, :, 1:] * hw).sum(dim=1)
            is_arrow = (
                (arrow_buf >= 0)
                & (arrow_buf < constants.N_ARROW_CLASSES)
                & valid_hist.view(1, m_cap)
            )
            p_copy = p_copy * is_arrow.unsqueeze(1).float()
            safe_arrows = torch.where(
                is_arrow, arrow_buf, constants.N_ARROW_CLASSES
            ).unsqueeze(1)
            copy_dist_buf = p_copy.new_zeros(
                (b, q_len, constants.N_ARROW_CLASSES + 1)
            ).scatter_add_(-1, safe_arrows, p_copy)
            copy_dist = copy_dist_buf[:, :, : constants.N_ARROW_CLASSES]
            beta = nn_func.softplus(self.copy_scale.float()) * torch.sigmoid(
                self.copy_gate_proj(h_out).float()
            )
            copy_delta = beta * copy_dist
            prev_h.copy_(h[:, -1:].detach())
            prev_aud.copy_(aud_q[:, -1:].to(dtype).detach())
            return h_out, copy_delta, memory_state

        if isinstance(memory_state, tuple):
            prev_h, prev_aud, k_past, v_past, arrow_past = memory_state
            cur_arrow = (
                prev_tokens[:, 0:1].to(torch.long).clamp(0, constants.VOCAB_SIZE - 1)
            )
            k_new, v_new = self._project_kv(prev_h, prev_aud, cur_arrow, dtype)
            k_hist = torch.cat([k_past, k_new], dim=2)
            v_hist = torch.cat([v_past, v_new], dim=2)
            arrow_hist = torch.cat([arrow_past, cur_arrow], dim=1)
            k_full = torch.cat(
                [self.null_k.to(dtype).expand(b, -1, -1, -1), k_hist], dim=2
            )
            v_full = torch.cat(
                [self.null_v.to(dtype).expand(b, -1, -1, -1), v_hist], dim=2
            )
            scores = torch.matmul(q, k_full.transpose(-2, -1)).float() * scale
            alpha = torch.softmax(scores, dim=-1)
            ctx = (
                torch.matmul(alpha.to(dtype), v_full)
                .transpose(1, 2)
                .contiguous()
                .view(b, q_len, self.mem_dim)
            )
            past_arrows_for_copy = arrow_hist
        elif seq_len <= 1:
            k_hist = h.new_zeros((b, self.n_heads, 0, self.head_dim))
            v_hist = h.new_zeros((b, self.n_heads, 0, self.head_dim))
            arrow_hist = prev_tokens.new_zeros((b, 0), dtype=torch.long)
            v_null = self.null_v.to(dtype).expand(b, -1, -1, -1)
            alpha = h.new_ones((b, self.n_heads, q_len, 1), dtype=torch.float32)
            ctx = v_null.transpose(1, 2).contiguous().view(b, q_len, self.mem_dim)
            past_arrows_for_copy = arrow_hist
        else:
            past_arrows = (
                prev_tokens[:, 1:].to(torch.long).clamp(0, constants.VOCAB_SIZE - 1)
            )
            k_hist, v_hist = self._project_kv(
                h[:, :-1], aud_rhy[:, :-1], past_arrows, dtype
            )
            arrow_hist = past_arrows
            k_full = torch.cat(
                [self.null_k.to(dtype).expand(b, -1, -1, -1), k_hist], dim=2
            )
            v_full = torch.cat(
                [self.null_v.to(dtype).expand(b, -1, -1, -1), v_hist], dim=2
            )
            scores_raw = torch.matmul(q * scale, k_full.transpose(-2, -1))
            scores = scores_raw if dtype == torch.bfloat16 else scores_raw.float()
            if q_len == 1 and seq_len > 1:
                keep = torch.ones((1, 1, 1, seq_len), device=h.device, dtype=torch.bool)
            else:
                keep = torch.tril(
                    torch.ones((seq_len, seq_len), device=h.device, dtype=torch.bool)
                )[-q_len:, :].view(1, 1, q_len, seq_len)
            if valid_mask is not None:
                key_keep = torch.cat(
                    [
                        valid_mask.new_ones((b, 1), dtype=torch.bool),
                        valid_mask[:, :-1].to(torch.bool),
                    ],
                    dim=1,
                ).view(b, 1, 1, seq_len)
                keep = keep & key_keep
            scores = scores.masked_fill(~keep, -1e9)
            alpha = torch.softmax(scores, dim=-1)
            ctx = (
                torch.matmul(alpha.to(dtype), v_full)
                .transpose(1, 2)
                .contiguous()
                .view(b, q_len, self.mem_dim)
            )
            past_arrows_for_copy = past_arrows

        attn_out = self.out_norm(self.out_drop(self.out_proj(ctx)))
        h_out = h_q + torch.sigmoid(self.attn_gate(q_in)) * attn_out

        copy_delta = h.new_zeros(
            (b, q_len, constants.N_ARROW_CLASSES), dtype=torch.float32
        )
        if past_arrows_for_copy.shape[1] > 0:
            hw = nn_func.softmax(self.head_copy_logits.float(), dim=0).view(
                1, self.n_heads, 1, 1
            )
            p_copy = (alpha[:, :, :, 1:] * hw).sum(dim=1)
            is_arrow = (past_arrows_for_copy >= 0) & (
                past_arrows_for_copy < constants.N_ARROW_CLASSES
            )
            p_copy = p_copy * is_arrow.unsqueeze(1).float()
            safe_arrows = past_arrows_for_copy.clamp(0, constants.N_ARROW_CLASSES - 1)
            if h.device.type == "cuda":
                idx = safe_arrows.unsqueeze(1).expand(b, q_len, -1)
                copy_dist = p_copy.new_zeros(
                    (b, q_len, constants.N_ARROW_CLASSES)
                ).scatter_add(-1, idx, p_copy)
            else:
                copy_dt = dtype if dtype == torch.bfloat16 else p_copy.dtype
                arrow_one_hot = nn_func.one_hot(
                    safe_arrows, constants.N_ARROW_CLASSES
                ).to(copy_dt)
                copy_dist = torch.bmm(p_copy.to(copy_dt), arrow_one_hot).float()
            beta = nn_func.softplus(self.copy_scale.float()) * torch.sigmoid(
                self.copy_gate_proj(h_out).float()
            )
            copy_delta = beta * copy_dist

        next_state = (
            h[:, -1:].detach(),
            aud_q[:, -1:].to(dtype).detach(),
            k_hist,
            v_hist,
            arrow_hist,
        )
        return h_out, copy_delta, next_state
