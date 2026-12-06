"""PyTorch step selection models: DDC LSTM, DDCL ConvLSTM, and ITGPT Transformer."""

from __future__ import annotations

import math
import pathlib
from typing import Any, cast

import torch
from torch import nn
from torch.nn import functional as nn_func

from stepcovnet import runtime
from stepcovnet.ddcl import models as ddcl_models
from stepcovnet.itgpt import transformer as itgpt_tx
from stepcovnet.selection import config, constants


def _init_module(module: nn.Module) -> None:
    """Apply Xavier uniform weights and zero biases to linear/conv layers.

    Args:
        module: PyTorch layer to initialize in place.
    """
    if isinstance(module, (nn.Linear, nn.Conv1d, nn.Conv2d)):
        nn.init.xavier_uniform_(module.weight)
        if module.bias is not None:
            nn.init.zeros_(module.bias)


def _run_lstm(
    lstm: nn.LSTM,
    x: torch.Tensor,
    hidden: tuple[torch.Tensor, torch.Tensor] | None = None,
) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor]]:
    """Run ``nn.LSTM`` safely under CPU bfloat16 or CUDA AMP autocast."""
    if x.device.type == "cpu" and torch.is_autocast_cpu_enabled():
        with torch.amp.autocast("cpu", enabled=False):
            x_fp32 = x.float()
            h_fp32 = (
                (hidden[0].float(), hidden[1].float()) if hidden is not None else None
            )
            return lstm(x_fp32) if h_fp32 is None else lstm(x_fp32, h_fp32)
    if hidden is not None:
        target_dtype = (
            torch.get_autocast_dtype("cuda")
            if (x.device.type == "cuda" and torch.is_autocast_enabled("cuda"))
            else x.dtype
        )
        if hidden[0].dtype != target_dtype or hidden[1].dtype != target_dtype:
            hidden = (hidden[0].to(target_dtype), hidden[1].to(target_dtype))
    return lstm(x) if hidden is None else lstm(x, hidden)


def _make_arrow_head(in_dim: int, *, use_k4: bool) -> nn.Module:
    """Create a 256-class output projection (dense Linear or K4EquivariantHead)."""
    if not use_k4:
        head = nn.Linear(in_dim, constants.N_ARROW_CLASSES)
        _init_module(head)
        return head
    from stepcovnet.selection.gla_model import (  # noqa: PLC0415
        K4EquivariantHead,
    )

    stream_dim = max(8, int(in_dim) // 4)
    in_proj_dim = None if (4 * stream_dim == int(in_dim)) else int(in_dim)
    return K4EquivariantHead(stream_dim, in_dim=in_proj_dim)


def is_attention_seq_model(model: nn.Module) -> bool:
    """Return True if ``model`` is an ITGPT, GLA-hybrid, K4-GLA, or K4-ITGPT model."""
    from stepcovnet.selection.gla_model import (  # noqa: PLC0415
        GlaHybridSelectionModel,
        K4StreamGlaSelectionModel,
    )
    from stepcovnet.selection.k4_itgpt_model import (  # noqa: PLC0415
        K4StreamItgptSelectionModel,
    )

    raw = getattr(model, "_orig_mod", model)
    return isinstance(
        raw,
        (
            ItgptSelectionModel,
            GlaHybridSelectionModel,
            K4StreamGlaSelectionModel,
            K4StreamItgptSelectionModel,
        ),
    )


class MotifV3CandidateHead(nn.Module):
    """Multi-candidate cross-attention + optional causal K4 pointer-copy gate.

    Consumes all ``K`` causal Motif v3 candidates per step and fuses a learned
    candidate context into the decoder hidden state, optionally adding a
    gated Klein-4 pointer-copy distribution over ``256`` arrow classes.

    Args:
        hidden_dim: Decoder hidden feature dimension.
        cand_dim: Per-candidate feature width (default ``55``).
        v3_dim: Internal projection width for candidate attention/scoring.
        n_heads: Preferred attention head count (auto-adjusted to divide ``v3_dim``).
        dropout: Dropout probability inside candidate MLP and attention output.
        use_attention: Enable multi-head candidate cross-attention residual.
        use_pointer_copy: Enable causal Klein-4 pointer-copy logit gate.
    """

    def __init__(
        self,
        *,
        hidden_dim: int,
        cand_dim: int = constants.MOTIF_V3_CAND_DIM,
        v3_dim: int = 64,
        n_heads: int = 4,
        dropout: float = 0.1,
        use_attention: bool = True,
        use_pointer_copy: bool = False,
    ) -> None:
        super().__init__()
        self.hidden_dim = int(hidden_dim)
        self.cand_dim = int(cand_dim)
        self.v3_dim = max(8, int(v3_dim))
        self.use_attention = bool(use_attention)
        self.use_pointer_copy = bool(use_pointer_copy)

        heads = max(1, min(int(n_heads), self.v3_dim))
        while self.v3_dim % heads != 0:
            heads -= 1
        self.n_heads = heads
        self.head_dim = self.v3_dim // self.n_heads

        self.h_norm = nn.LayerNorm(self.hidden_dim)
        self.cand_mlp = nn.Sequential(
            nn.Linear(self.cand_dim, self.v3_dim),
            nn.GELU(),
            nn.Dropout(float(dropout)),
            nn.Linear(self.v3_dim, self.v3_dim),
            nn.LayerNorm(self.v3_dim),
        )
        for layer in self.cand_mlp:
            _init_module(layer)

        self.q_proj: nn.Linear | None = None
        self.k_proj: nn.Linear | None = None
        self.v_proj: nn.Linear | None = None
        self.cand_bias: nn.Linear | None = None
        self.out_proj: nn.Linear | None = None
        self.attn_drop: nn.Dropout | None = None
        self.attn_out_norm: nn.LayerNorm | None = None
        self.attn_gate: nn.Linear | None = None
        if self.use_attention:
            self.q_proj = nn.Linear(self.hidden_dim, self.v3_dim)
            self.k_proj = nn.Linear(self.v3_dim, self.v3_dim)
            self.v_proj = nn.Linear(self.v3_dim, self.v3_dim)
            self.cand_bias = nn.Linear(self.v3_dim, self.n_heads)
            self.out_proj = nn.Linear(self.v3_dim, self.hidden_dim)
            self.attn_drop = nn.Dropout(float(dropout))
            self.attn_out_norm = nn.LayerNorm(self.hidden_dim)
            attn_gate = nn.Linear(self.hidden_dim, self.hidden_dim)
            for layer in (
                self.q_proj,
                self.k_proj,
                self.v_proj,
                self.cand_bias,
                self.out_proj,
            ):
                _init_module(layer)
            nn.init.zeros_(attn_gate.weight)
            nn.init.zeros_(attn_gate.bias)
            self.attn_gate = attn_gate

        self.copy_h_proj: nn.Linear | None = None
        self.copy_c_proj: nn.Linear | None = None
        self.copy_k4_head: nn.Linear | None = None
        self.copy_gate_proj: nn.Linear | None = None
        self.copy_scale: nn.Parameter | None = None
        if self.use_pointer_copy:
            self.copy_h_proj = nn.Linear(self.hidden_dim, self.v3_dim)
            self.copy_c_proj = nn.Linear(self.v3_dim, self.v3_dim)
            self.copy_k4_head = nn.Linear(self.v3_dim, 4)
            copy_gate_proj = nn.Linear(self.hidden_dim, 1)
            self.copy_scale = nn.Parameter(torch.tensor(0.5, dtype=torch.float32))
            for layer in (self.copy_h_proj, self.copy_c_proj, self.copy_k4_head):
                _init_module(layer)
            nn.init.zeros_(copy_gate_proj.weight)
            nn.init.constant_(copy_gate_proj.bias, -1.0)
            self.copy_gate_proj = copy_gate_proj

    def forward(
        self,
        h: torch.Tensor,
        cand_feats: torch.Tensor,
        cand_targets: torch.Tensor | None = None,
        cand_valid: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Attend over ``K`` candidates and optionally emit a K4 copy logit delta.

        Args:
            h: Decoder hidden states ``(B, L, hidden_dim)``.
            cand_feats: Candidate features ``(B, L, K, cand_dim)``.
            cand_targets: Optional K4 arrow targets ``(B, L, K, 4)`` int64.
            cand_valid: Optional boolean validity mask ``(B, L, K)``.

        Returns:
            Tuple ``(h_enhanced, copy_logit_delta)`` with shapes
            ``(B, L, hidden_dim)`` and ``(B, L, 256)`` float32.
        """
        b, seq_len, k_cap, _ = cand_feats.shape
        valid = (
            cand_valid.to(torch.bool)
            if cand_valid is not None
            else (cand_feats[..., 0] > 0.5)
        )
        has_any = valid.any(dim=-1, keepdim=True)  # (B, L, 1)
        has_any_f = has_any.to(h.dtype)

        safe_valid = valid.clone()
        if k_cap > 0:
            safe_valid[..., 0] = safe_valid[..., 0] | (~has_any[..., 0])

        h_normed = self.h_norm(h)
        c_emb = self.cand_mlp(cand_feats.to(h.dtype))

        h_out = h
        if self.use_attention:
            assert (
                self.q_proj is not None
                and self.k_proj is not None
                and self.v_proj is not None
                and self.cand_bias is not None
                and self.out_proj is not None
                and self.attn_drop is not None
                and self.attn_out_norm is not None
                and self.attn_gate is not None
            )
            q = self.q_proj(h_normed).view(b, seq_len, self.n_heads, 1, self.head_dim)
            k = (
                self.k_proj(c_emb)
                .view(b, seq_len, k_cap, self.n_heads, self.head_dim)
                .permute(0, 1, 3, 2, 4)
            )
            v = (
                self.v_proj(c_emb)
                .view(b, seq_len, k_cap, self.n_heads, self.head_dim)
                .permute(0, 1, 3, 2, 4)
            )
            scores = torch.matmul(q, k.transpose(-2, -1)).squeeze(-2) / math.sqrt(
                float(self.head_dim)
            )
            scores = scores + self.cand_bias(c_emb).permute(0, 1, 3, 2)
            scores = scores.masked_fill(~safe_valid[:, :, None, :], -1e4)
            attn = torch.softmax(scores.float(), dim=-1).to(h.dtype)
            attn = attn * valid[:, :, None, :].to(h.dtype)
            ctx = (
                torch.matmul(attn.unsqueeze(-2), v)
                .squeeze(-2)
                .reshape(b, seq_len, self.v3_dim)
            )
            attn_out = self.attn_out_norm(self.attn_drop(self.out_proj(ctx)))
            gate = torch.sigmoid(self.attn_gate(h_normed)) * has_any_f
            h_out = h + gate * attn_out

        copy_delta = h.new_zeros(
            (b, seq_len, constants.N_ARROW_CLASSES), dtype=torch.float32
        )
        if self.use_pointer_copy and cand_targets is not None and k_cap > 0:
            assert (
                self.copy_h_proj is not None
                and self.copy_c_proj is not None
                and self.copy_k4_head is not None
                and self.copy_gate_proj is not None
                and self.copy_scale is not None
            )
            pair = nn_func.gelu(
                self.copy_h_proj(h_normed).unsqueeze(2) + self.copy_c_proj(c_emb)
            )
            k4_logits = self.copy_k4_head(pair).masked_fill(
                ~safe_valid[..., None], -1e4
            )
            k4_probs = torch.softmax(
                k4_logits.float().reshape(b, seq_len, k_cap * 4), dim=-1
            )
            k4_probs = k4_probs * valid.float().repeat_interleave(4, dim=-1)
            flat_targets = (
                cand_targets.to(torch.long)
                .clamp(0, constants.N_ARROW_CLASSES - 1)
                .reshape(b, seq_len, k_cap * 4)
            )
            copy_dist = k4_probs.new_zeros((b, seq_len, constants.N_ARROW_CLASSES))
            copy_dist = copy_dist.scatter_add(-1, flat_targets, k4_probs)
            copy_gate = (
                nn_func.softplus(self.copy_scale.float())
                * torch.sigmoid(self.copy_gate_proj(h_out).float())
                * has_any.float()
            )
            copy_delta = copy_gate * copy_dist

        return h_out, copy_delta


def _select_step_slice(
    tensor: torch.Tensor,
    step_idx: int | torch.Tensor,
    *,
    keep_time_dim: bool = True,
) -> torch.Tensor:
    """Slice ``tensor[:, step_idx]`` cleanly for both Python ints and 0-d tensors."""
    if isinstance(step_idx, torch.Tensor):
        sel = tensor.index_select(1, step_idx.reshape(1))
        return sel if keep_time_dim else sel.squeeze(1)
    idx = int(step_idx)
    return tensor[:, idx : idx + 1] if keep_time_dim else tensor[:, idx]


def _slice_mem_state(mem_state: Any, active_b: int) -> Any:
    """Slice dynamic tuple or static dict causal-memory cache to ``:active_b``."""
    if mem_state is None:
        return None
    n = int(active_b)
    if isinstance(mem_state, dict):
        return {
            **mem_state,
            "prev_h": mem_state["prev_h"][:n],
            "prev_aud": mem_state["prev_aud"][:n],
            "k_buf": mem_state["k_buf"][:n],
            "v_buf": mem_state["v_buf"][:n],
            "arrow_buf": mem_state["arrow_buf"][:n],
        }
    return tuple(t[:n] for t in mem_state)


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
            _init_module(layer)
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
        return {
            "static": True,
            "prev_h": torch.zeros((b, 1, self.hidden_dim), device=device, dtype=dtype),
            "prev_aud": torch.zeros(
                (b, 1, self.audio_rhythm_dim), device=device, dtype=dtype
            ),
            "k_buf": torch.zeros(
                (b, self.n_heads, m_cap, self.head_dim), device=device, dtype=dtype
            ),
            "v_buf": torch.zeros(
                (b, self.n_heads, m_cap, self.head_dim), device=device, dtype=dtype
            ),
            "arrow_buf": torch.zeros((b, m_cap), device=device, dtype=torch.long),
            "slots": torch.arange(m_cap, device=device, dtype=torch.long),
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
            safe_arrows = arrow_buf.clamp(0, constants.N_ARROW_CLASSES - 1).unsqueeze(1)
            copy_dist = p_copy.new_zeros(
                (b, q_len, constants.N_ARROW_CLASSES)
            ).scatter_add_(-1, safe_arrows, p_copy)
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
            scores = torch.matmul(q, k_full.transpose(-2, -1)).float() * scale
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
            alpha = torch.softmax(scores, dim=-1) * keep.float()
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
            arrow_one_hot = nn_func.one_hot(safe_arrows, constants.N_ARROW_CLASSES).to(
                p_copy.dtype
            )
            copy_dist = torch.bmm(p_copy, arrow_one_hot).float()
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


class DdcSelectionModel(nn.Module):
    """Paper-faithful DDC conditional LSTM step selector (`donahue2017ddc` §4.4).

    Uses a 17-dim bag-of-arrows representation (or learned embedding) for the
    previous step concatenated with real-valued rhythm side features
    ``[delta_beat_prev, delta_beat_next, beat_phase]``, passed through a
    2-layer 128-unit LSTM with 50% dropout and a 256-class softmax head.

    Attributes:
        bag_table: Registered buffer holding the ``(258, 17)`` bag-of-arrows table.
        audio_aux_idx: Non-persistent buffer of non-autoregressive aux indices.
        audio_aux_idx: Non-persistent buffer of non-autoregressive aux indices
            used when ``use_biaudio_encoder=True``.

    Args:
        aux_dim: Number of per-step scalar auxiliary features.
        lstm_units: Hidden units per LSTM layer (paper: ``128``).
        lstm_layers: Number of stacked LSTM layers (paper: ``2``).
        dropout_rate: Input-to-output dropout after LSTM layers (paper: ``0.5``).
        use_bag_of_arrows: When True, use fixed 17-dim DDC bag-of-arrows lookup.
        use_aux_head_skip: When True, add a per-step causal residual MLP
            projecting ``aux`` directly into ``lstm_units`` before ``head``.
        aux_head_skip_dim: Hidden width of the optional ``aux_head_skip`` MLP.
        use_motif_v3_attention: Enable Motif v3 multi-candidate cross-attention.
        use_motif_v3_pointer_copy: Enable Motif v3 causal K4 pointer-copy gate.
        motif_v3_dim: Hidden width inside :class:`MotifV3CandidateHead`.
        motif_v3_cand_dim: Per-candidate input feature width for Motif v3.
        use_biaudio_encoder: Enable bidirectional Transformer over
            ``audio_aux_indices`` fused causally before ``head``.
        biaudio_layers: Layer count for the bidirectional audio-rhythm encoder.
        biaudio_dim: Optional hidden width for the bidirectional audio-rhythm
            encoder (``0`` preserves legacy ``max(32, lstm_units)``).
        audio_aux_indices: Non-autoregressive aux column indices.
        use_ddc_step_mert: Project pre-pooled ``(2, D)`` pre/post onset MERT
            step features into the LSTM input and optional BiAudio encoder.
        mert_dim: Input per-frame MERT embedding dimension.
        ddc_step_mert_dim: Hidden projection width for step MERT features.
        ddc_step_mert_bottleneck_dim: Optional compact bottleneck width
            (``> 0``) for ``use_ddc_step_mert`` using ``Linear + LayerNorm +
            GELU + Dropout`` directly into LSTM/BiAudio (``0`` = legacy).
        ddc_step_mert_dropout: Dropout rate on projected step MERT features.
        use_causal_song_memory: Enable full-song causal memory attention +
            Klein-4 equivariant pointer-copy logit bias.
        causal_song_memory_dim: Hidden width inside
            :class:`FullSongCausalMemoryHead`.
        mtp_horizons: Optional number of auxiliary multi-token prediction heads
            ``t+1 .. t+K`` (``0`` disables).
        use_k4_equivariant_head: Replace dense ``Linear(lstm_units, 256)`` heads
            with orbit-shared :class:`K4EquivariantHead` (default ``False``).
    """

    bag_table: torch.Tensor
    audio_aux_idx: torch.Tensor

    def __init__(
        self,
        *,
        aux_dim: int,
        lstm_units: int = 128,
        lstm_layers: int = 2,
        dropout_rate: float = 0.5,
        use_bag_of_arrows: bool = True,
        use_aux_head_skip: bool = False,
        aux_head_skip_dim: int = 128,
        use_motif_v3_attention: bool = False,
        use_motif_v3_pointer_copy: bool = False,
        motif_v3_dim: int = 64,
        motif_v3_cand_dim: int = constants.MOTIF_V3_CAND_DIM,
        use_biaudio_encoder: bool = False,
        biaudio_layers: int = 2,
        biaudio_dim: int = 0,
        audio_aux_indices: tuple[int, ...] | None = None,
        use_ddc_step_mert: bool = False,
        mert_dim: int = constants.MERT_DIM,
        ddc_step_mert_dim: int = 128,
        ddc_step_mert_bottleneck_dim: int = 0,
        ddc_step_mert_dropout: float = 0.3,
        use_causal_song_memory: bool = False,
        causal_song_memory_dim: int = 64,
        mtp_horizons: int = 0,
        use_k4_equivariant_head: bool = False,
    ) -> None:
        super().__init__()
        self.aux_dim = int(aux_dim)
        self.lstm_units = int(lstm_units)
        self.lstm_layers = int(lstm_layers)
        self.dropout_rate = float(dropout_rate)
        self.use_bag_of_arrows = bool(use_bag_of_arrows)
        self.use_aux_head_skip = bool(use_aux_head_skip)
        self.aux_head_skip_dim = int(aux_head_skip_dim)
        self.use_motif_v3_attention = bool(use_motif_v3_attention)
        self.use_motif_v3_pointer_copy = bool(use_motif_v3_pointer_copy)
        self.use_biaudio_encoder = bool(use_biaudio_encoder)
        self.use_ddc_step_mert = bool(use_ddc_step_mert)
        self.mert_dim = max(1, int(mert_dim))
        self.ddc_step_mert_dim = max(1, int(ddc_step_mert_dim))
        self.ddc_step_mert_bottleneck_dim = max(0, int(ddc_step_mert_bottleneck_dim))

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

        if self.use_bag_of_arrows:
            self.register_buffer(
                "bag_table",
                torch.from_numpy(constants.BAG_OF_ARROWS_TABLE.copy()),
                persistent=False,
            )
            self.token_emb: nn.Embedding | None = None
            tok_dim = constants.BAG_OF_ARROWS_DIM
        else:
            self.register_buffer("bag_table", torch.empty(0), persistent=False)
            self.token_emb = nn.Embedding(constants.VOCAB_SIZE, self.lstm_units)
            tok_dim = self.lstm_units

        self.step_mert_norm: itgpt_tx.ItgptRmsNorm | None = None
        self.step_mert_proj: nn.Module | None = None
        self.step_mert_drop: nn.Dropout | None = None
        step_mert_in = 0
        if self.use_ddc_step_mert:
            self.step_mert_norm = itgpt_tx.ItgptRmsNorm(self.mert_dim)
            if self.ddc_step_mert_bottleneck_dim > 0:
                b_dim = self.ddc_step_mert_bottleneck_dim
                proj_seq = nn.Sequential(
                    nn.Linear(self.mert_dim * 2, b_dim),
                    nn.LayerNorm(b_dim),
                    nn.GELU(),
                    nn.Dropout(float(ddc_step_mert_dropout)),
                )
                proj_seq.apply(_init_module)
                self.step_mert_proj = proj_seq
                step_mert_in = b_dim
            else:
                self.step_mert_proj = nn.Linear(
                    self.mert_dim * 2, self.ddc_step_mert_dim
                )
                self.step_mert_drop = nn.Dropout(float(ddc_step_mert_dropout))
                _init_module(self.step_mert_proj)
                step_mert_in = self.ddc_step_mert_dim

        self.lstm = nn.LSTM(
            input_size=tok_dim + self.aux_dim + step_mert_in,
            hidden_size=self.lstm_units,
            num_layers=self.lstm_layers,
            batch_first=True,
            dropout=self.dropout_rate if self.lstm_layers > 1 else 0.0,
        )
        self.out_drop = nn.Dropout(self.dropout_rate)
        self.aux_head_skip: nn.Sequential | None
        if self.use_aux_head_skip:
            skip_w = max(1, int(self.aux_head_skip_dim))
            self.aux_head_skip = nn.Sequential(
                nn.Linear(self.aux_dim, skip_w),
                nn.GELU(),
                nn.Dropout(self.dropout_rate),
                nn.Linear(skip_w, self.lstm_units),
                nn.LayerNorm(self.lstm_units),
            )
            self.aux_head_skip.apply(_init_module)
        else:
            self.aux_head_skip = None

        self.biaudio_encoder: BidirectionalAudioRhythmEncoder | None = None
        self.biaudio_proj: nn.Linear | None = None
        self.biaudio_gate: nn.Parameter | None = None
        self.biaudio_drop: nn.Dropout | None = None
        d_bi = 0
        if self.use_biaudio_encoder:
            d_bi = (
                int(biaudio_dim) if int(biaudio_dim) > 0 else max(32, self.lstm_units)
            )
            bi_heads = 4
            while d_bi % bi_heads != 0:
                bi_heads -= 1
            self.biaudio_encoder = BidirectionalAudioRhythmEncoder(
                audio_aux_dim=len(resolved_audio_aux) + step_mert_in,
                d_model=d_bi,
                n_heads=bi_heads,
                n_layers=int(biaudio_layers),
                dropout=min(0.2, self.dropout_rate),
            )
            self.biaudio_proj = nn.Linear(d_bi, self.lstm_units)
            self.biaudio_gate = nn.Parameter(torch.full((self.lstm_units,), 0.1))
            self.biaudio_drop = nn.Dropout(self.dropout_rate)
            _init_module(self.biaudio_proj)

        self.motif_v3_head: MotifV3CandidateHead | None = (
            MotifV3CandidateHead(
                hidden_dim=self.lstm_units,
                cand_dim=int(motif_v3_cand_dim),
                v3_dim=int(motif_v3_dim),
                dropout=min(0.2, self.dropout_rate),
                use_attention=self.use_motif_v3_attention,
                use_pointer_copy=self.use_motif_v3_pointer_copy,
            )
            if (self.use_motif_v3_attention or self.use_motif_v3_pointer_copy)
            else None
        )
        self.use_causal_song_memory = bool(use_causal_song_memory)
        self.causal_song_memory_head: FullSongCausalMemoryHead | None = (
            FullSongCausalMemoryHead(
                hidden_dim=self.lstm_units,
                audio_rhythm_dim=len(resolved_audio_aux) + step_mert_in + d_bi,
                mem_dim=int(causal_song_memory_dim),
                n_heads=4,
                dropout=min(0.2, self.dropout_rate),
            )
            if self.use_causal_song_memory
            else None
        )
        self.use_k4_equivariant_head = bool(use_k4_equivariant_head)
        self.head: nn.Module = _make_arrow_head(
            self.lstm_units, use_k4=self.use_k4_equivariant_head
        )
        self.mtp_horizons = max(0, int(mtp_horizons))
        self.mtp_heads: nn.ModuleList | None = None
        if self.mtp_horizons > 0:
            self.mtp_heads = nn.ModuleList(
                [
                    _make_arrow_head(
                        self.lstm_units, use_k4=self.use_k4_equivariant_head
                    )
                    for _ in range(self.mtp_horizons)
                ]
            )

    def _embed_tokens(self, prev_tokens: torch.Tensor) -> torch.Tensor:
        toks = prev_tokens.to(torch.long).clamp(0, constants.VOCAB_SIZE - 1)
        if self.use_bag_of_arrows:
            return nn_func.embedding(toks, self.bag_table)
        assert self.token_emb is not None
        return self.token_emb(toks)

    def _encode_step_mert(
        self, step_audio: torch.Tensor | None, target_dtype: torch.dtype
    ) -> torch.Tensor:
        if step_audio is None:
            raise ValueError("step_audio is required when use_ddc_step_mert=True")
        assert self.step_mert_norm is not None and self.step_mert_proj is not None
        aud = _match_audio_dtype(step_audio, target_dtype)
        win_len = int(aud.shape[2])
        if win_len == 2:
            pre_mean = aud[:, :, 0, :]
            post_mean = aud[:, :, 1, :]
        else:
            mid = win_len // 2
            pre_mean = aud[:, :, : mid + 1, :].mean(dim=2)
            post_mean = aud[:, :, mid:, :].mean(dim=2)
        pooled = torch.cat(
            [self.step_mert_norm(pre_mean), self.step_mert_norm(post_mean)],
            dim=-1,
        )
        if self.ddc_step_mert_bottleneck_dim > 0:
            return self.step_mert_proj(pooled).to(target_dtype)
        assert self.step_mert_drop is not None
        return self.step_mert_drop(nn_func.gelu(self.step_mert_proj(pooled))).to(
            target_dtype
        )

    def encode_step_mert(
        self, step_audio: torch.Tensor, target_dtype: torch.dtype
    ) -> torch.Tensor:
        """Encode per-step pre-pooled/window MERT features to ``target_dtype``."""
        return self._encode_step_mert(step_audio, target_dtype)

    def _build_biaudio_input(
        self, aux: torch.Tensor, step_mert_emb: torch.Tensor | None
    ) -> torch.Tensor:
        aux_for_audio = (
            aux.index_select(-1, self.audio_aux_idx) if self._slice_audio_aux else aux
        )
        if step_mert_emb is not None:
            return torch.cat([aux_for_audio, step_mert_emb], dim=-1)
        return aux_for_audio

    def encode_biaudio_context(
        self,
        aux: torch.Tensor,
        *,
        step_audio: torch.Tensor | None = None,
        step_mert_emb: torch.Tensor | None = None,
        valid_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Encode non-autoregressive audio-rhythm aux context ``(B, L, D)``.

        Args:
            aux: Per-step auxiliary tensor ``(B, L, aux_dim)``.
            step_audio: Optional pre-pooled ``(B, L, 2, D)`` or raw
                ``(B, L, W, D)`` step MERT features when ``use_ddc_step_mert=True``.
            step_mert_emb: Optional pre-encoded step MERT embeddings
                ``(B, L, D_mert_hidden)`` to skip duplicate projections.
            valid_mask: Optional boolean validity mask ``(B, L)``.

        Returns:
            Encoded context tensor ``(B, L, d_bi)``.
        """
        assert self.biaudio_encoder is not None
        eff_step_mert = (
            step_mert_emb
            if step_mert_emb is not None
            else (
                self._encode_step_mert(step_audio, aux.dtype)
                if self.use_ddc_step_mert
                else None
            )
        )
        return self.biaudio_encoder(
            self._build_biaudio_input(aux, eff_step_mert),
            valid_mask=valid_mask,
        )

    def forward(
        self,
        prev_tokens: torch.Tensor,
        aux: torch.Tensor,
        *,
        step_audio: torch.Tensor | None = None,
        step_mert_emb: torch.Tensor | None = None,
        hidden: tuple[torch.Tensor, torch.Tensor] | None = None,
        valid_mask: torch.Tensor | None = None,
        biaudio_ctx: torch.Tensor | None = None,
        motif_cand_feats: torch.Tensor | None = None,
        motif_cand_targets: torch.Tensor | None = None,
        motif_cand_valid: torch.Tensor | None = None,
        memory_state: tuple[torch.Tensor, ...] | None = None,
        return_future: bool = False,
    ) -> dict[str, Any]:
        """Run causal LSTM forward pass returning ``logits`` ``(B, L, 256)``.

        Args:
            prev_tokens: Previous arrow token IDs ``(B, L)``.
            aux: Per-step rhythm/side features ``(B, L, aux_dim)``.
            step_audio: Optional pre-pooled ``(B, L, 2, D)`` or raw
                ``(B, L, W, D)`` step MERT features when ``use_ddc_step_mert=True``.
            step_mert_emb: Optional pre-encoded step MERT embeddings
                ``(B, L, D_mert_hidden)`` to skip redundant projection.
            hidden: Optional ``(h, c)`` LSTM state for incremental decoding.
            valid_mask: Optional boolean validity mask ``(B, L)``.
            biaudio_ctx: Optional pre-encoded bidirectional audio/rhythm context.
            motif_cand_feats: Optional Motif v3 candidate tensor ``(B, L, K, 55)``.
            motif_cand_targets: Optional Motif v3 K4 target tensor ``(B, L, K, 4)``.
            motif_cand_valid: Optional Motif v3 candidate mask ``(B, L, K)``.
            memory_state: Optional cached KV tuple from the previous incremental
                step when ``use_causal_song_memory=True``.

        Returns:
            Dict with ``logits`` ``(B, L, 256)``, ``hidden`` tuple, and
            optional ``memory_state``.
        """
        seq_len = int(prev_tokens.shape[1])
        tok_feat = self._embed_tokens(prev_tokens).to(aux.dtype)
        eff_step_mert = (
            step_mert_emb.to(aux.dtype)
            if step_mert_emb is not None
            else (
                self._encode_step_mert(step_audio, aux.dtype)
                if self.use_ddc_step_mert
                else None
            )
        )
        x = (
            torch.cat([tok_feat, aux, eff_step_mert], dim=-1)
            if eff_step_mert is not None
            else torch.cat([tok_feat, aux], dim=-1)
        )
        out, next_hidden = _run_lstm(self.lstm, x, hidden)
        h = self.out_drop(out)
        if self.aux_head_skip is not None:
            h = h + self.aux_head_skip(aux.to(h.dtype))
        b_ctx_mem: torch.Tensor | None = None
        if (
            self.biaudio_encoder is not None
            and self.biaudio_proj is not None
            and self.biaudio_gate is not None
            and self.biaudio_drop is not None
        ):
            b_ctx = (
                biaudio_ctx
                if biaudio_ctx is not None
                else self.biaudio_encoder(
                    self._build_biaudio_input(aux, eff_step_mert),
                    valid_mask=valid_mask,
                )
            )
            b_ctx_mem = b_ctx
            h = h + self.biaudio_drop(
                self.biaudio_gate.to(h.dtype)
                * self.biaudio_proj(b_ctx[:, :seq_len, :].to(h.dtype))
            )
        future_logits = (
            [m_head(h).float() for m_head in self.mtp_heads]
            if (return_future and self.mtp_heads is not None)
            else []
        )
        copy_delta: torch.Tensor | None = None
        if self.motif_v3_head is not None and motif_cand_feats is not None:
            h, copy_delta = self.motif_v3_head(
                h, motif_cand_feats, motif_cand_targets, motif_cand_valid
            )
        next_mem_state: tuple[torch.Tensor, ...] | None = None
        if self.causal_song_memory_head is not None:
            aud_for_mem = self._build_biaudio_input(aux, eff_step_mert)
            if b_ctx_mem is not None:
                aud_for_mem = torch.cat(
                    [aud_for_mem, b_ctx_mem[:, :seq_len, :].to(aud_for_mem.dtype)],
                    dim=-1,
                )
            h, mem_copy_delta, next_mem_state = self.causal_song_memory_head(
                h,
                aud_for_mem,
                prev_tokens,
                valid_mask=valid_mask,
                memory_state=memory_state,
            )
            copy_delta = (
                mem_copy_delta if copy_delta is None else (copy_delta + mem_copy_delta)
            )
        logits = self.head(h).float()
        if copy_delta is not None:
            logits = logits + copy_delta
        res: dict[str, Any] = {"logits": logits, "hidden": next_hidden}
        if next_mem_state is not None:
            res["memory_state"] = next_mem_state
        if return_future and self.mtp_heads is not None:
            res["future_logits"] = future_logits
        return res

    def init_freerun_cache(
        self,
        batch_size: int,
        *,
        step_mert_emb: torch.Tensor | None = None,
        biaudio_ctx: torch.Tensor | None = None,
        max_steps: int | None = None,
        static_cache: bool = False,
        device: torch.device | None = None,
        dtype: torch.dtype | None = None,
    ) -> dict[str, Any]:
        """Initialize incremental LSTM, audio, and optional static memory state."""
        eff_dev = (
            device
            if device is not None
            else (
                step_mert_emb.device
                if step_mert_emb is not None
                else (
                    biaudio_ctx.device
                    if biaudio_ctx is not None
                    else self.head.weight.device
                    if hasattr(self.head, "weight")
                    else next(self.parameters()).device
                )
            )
        )
        eff_dtype = (
            dtype
            if dtype is not None
            else (
                step_mert_emb.dtype
                if step_mert_emb is not None
                else (
                    biaudio_ctx.dtype
                    if biaudio_ctx is not None
                    else next(self.parameters()).dtype
                )
            )
        )
        b = max(1, int(batch_size))
        lstm_hidden: tuple[torch.Tensor, torch.Tensor] | None = None
        mem_state: Any = None
        if static_cache:
            lstm_dev = cast(torch.device, eff_dev)
            n_layers = cast(int, self.lstm_layers)
            n_units = int(self.lstm_units)
            lstm_hidden = (
                torch.zeros(
                    (n_layers, b, n_units),
                    device=lstm_dev,
                    dtype=eff_dtype,
                ),
                torch.zeros(
                    (n_layers, b, n_units),
                    device=lstm_dev,
                    dtype=eff_dtype,
                ),
            )
            if self.causal_song_memory_head is not None and max_steps is not None:
                mem_state = self.causal_song_memory_head.init_static_state(
                    b, int(max_steps), device=lstm_dev, dtype=eff_dtype
                )
        return {
            "lstm_hidden": lstm_hidden,
            "mem_state": mem_state,
            "step_mert_emb": step_mert_emb,
            "biaudio_ctx": biaudio_ctx,
            "static_cache": bool(static_cache),
        }

    def slice_freerun_cache(
        self, cache: dict[str, Any], active_b: int
    ) -> dict[str, Any]:
        """Slice cached DDC LSTM, audio, and memory state to ``:active_b``."""
        n = int(active_b)
        lstm_h = cache["lstm_hidden"]
        sme = cache.get("step_mert_emb")
        bi = cache.get("biaudio_ctx")
        return {
            "lstm_hidden": (
                (lstm_h[0][:, :n, :].contiguous(), lstm_h[1][:, :n, :].contiguous())
                if lstm_h is not None
                else None
            ),
            "mem_state": _slice_mem_state(cache.get("mem_state"), n),
            "step_mert_emb": sme[:n] if sme is not None else None,
            "biaudio_ctx": bi[:n] if bi is not None else None,
            "static_cache": bool(cache.get("static_cache", False)),
        }

    def forward_step(
        self,
        prev_token: torch.Tensor,
        aux_step: torch.Tensor,
        cache: dict[str, Any],
        *,
        step_idx: int | torch.Tensor,
        motif_cand_feats: torch.Tensor | None = None,
        motif_cand_targets: torch.Tensor | None = None,
        motif_cand_valid: torch.Tensor | None = None,
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        """Run one incremental DDC step returning ``({"logits": (B, 256)}, cache)``."""
        tok_in = prev_token.unsqueeze(1) if prev_token.ndim == 1 else prev_token
        aux_in = aux_step.unsqueeze(1) if aux_step.ndim == 2 else aux_step
        sme = cache.get("step_mert_emb")
        sme_step = (
            _select_step_slice(sme, step_idx, keep_time_dim=True).to(aux_in.dtype)
            if sme is not None
            else None
        )
        tok_feat = self._embed_tokens(tok_in).to(aux_in.dtype)
        x = (
            torch.cat([tok_feat, aux_in, sme_step], dim=-1)
            if sme_step is not None
            else torch.cat([tok_feat, aux_in], dim=-1)
        )
        cur_hidden = cache["lstm_hidden"]
        out, next_hidden = _run_lstm(self.lstm, x, cur_hidden)
        if cache.get("static_cache", False) and cur_hidden is not None:
            cur_hidden[0].copy_(next_hidden[0])
            cur_hidden[1].copy_(next_hidden[1])
            next_hidden = cur_hidden
        h = self.out_drop(out)
        if self.aux_head_skip is not None:
            h = h + self.aux_head_skip(aux_in.to(h.dtype))
        bi_ctx = cache.get("biaudio_ctx")
        bi_step = (
            _select_step_slice(bi_ctx, step_idx, keep_time_dim=True)
            if bi_ctx is not None
            else None
        )
        if (
            bi_step is not None
            and self.biaudio_proj is not None
            and self.biaudio_gate is not None
            and self.biaudio_drop is not None
        ):
            h = h + self.biaudio_drop(
                self.biaudio_gate.to(h.dtype) * self.biaudio_proj(bi_step.to(h.dtype))
            )
        copy_delta: torch.Tensor | None = None
        if self.motif_v3_head is not None and motif_cand_feats is not None:
            cf = (
                motif_cand_feats.unsqueeze(1)
                if motif_cand_feats.ndim == 3
                else motif_cand_feats
            )
            ct = (
                (
                    motif_cand_targets.unsqueeze(1)
                    if motif_cand_targets.ndim == 3
                    else motif_cand_targets
                )
                if motif_cand_targets is not None
                else None
            )
            cv = (
                (
                    motif_cand_valid.unsqueeze(1)
                    if motif_cand_valid.ndim == 2
                    else motif_cand_valid
                )
                if motif_cand_valid is not None
                else None
            )
            h, copy_delta = self.motif_v3_head(h, cf, ct, cv)
        next_mem_state = cache.get("mem_state")
        if self.causal_song_memory_head is not None:
            aud_for_mem = self._build_biaudio_input(aux_in, sme_step)
            if bi_step is not None:
                aud_for_mem = torch.cat(
                    [aud_for_mem, bi_step.to(aud_for_mem.dtype)], dim=-1
                )
            h, mem_copy_delta, next_mem_state = self.causal_song_memory_head(
                h,
                aud_for_mem,
                tok_in,
                memory_state=next_mem_state,
                step_idx=step_idx,
            )
            copy_delta = (
                mem_copy_delta if copy_delta is None else (copy_delta + mem_copy_delta)
            )
        logits = self.head(h).float()
        if copy_delta is not None:
            logits = logits + copy_delta
        next_cache = {
            **cache,
            "lstm_hidden": next_hidden,
            "mem_state": next_mem_state,
        }
        return {"logits": logits[:, 0, :]}, next_cache


class _DdclStepMelBranch(nn.Module):
    """Two-layer ConvLSTM2d + frequency MaxPool branch for DDCL step selection.

    Args:
        filters: Two-element tuple of ConvLSTM output channels (paper: ``8, 16``).
    """

    def __init__(self, filters: tuple[int, int] = (8, 16)) -> None:
        super().__init__()
        f0, f1 = int(filters[0]), int(filters[1])
        self.convlstm0 = ddcl_models.ConvLSTM2d(
            constants.MEL_N_CHANNELS, f0, (3, 3), go_backwards=False
        )
        self.pool0 = nn.MaxPool2d(kernel_size=(1, 3), stride=(1, 3))
        self.convlstm1 = ddcl_models.ConvLSTM2d(f0, f1, (3, 3), go_backwards=False)
        self.pool1 = nn.MaxPool2d(kernel_size=(1, 3), stride=(1, 3))

    def forward(self, audio_seq: torch.Tensor) -> torch.Tensor:
        """Encode ``(B, K, win, 80, 3)`` into flattened last-step features.

        Args:
            audio_seq: Sequence of ``K`` step log-mel windows ``(B, K, W, 80, 3)``.

        Returns:
            Flattened final-timestep feature vector ``(B, D_branch)``.
        """
        b, k = int(audio_seq.shape[0]), int(audio_seq.shape[1])
        x = audio_seq.permute(0, 1, 4, 2, 3).contiguous()  # (B, K, 3, W, 80)
        x = self.convlstm0(x)
        c0, h0, w0 = int(x.shape[2]), int(x.shape[3]), int(x.shape[4])
        x = self.pool0(x.reshape(b * k, c0, h0, w0))
        x = x.reshape(b, k, c0, int(x.shape[2]), int(x.shape[3]))
        x = self.convlstm1(x)
        # Only need final timestep (target step t) after second ConvLSTM.
        last = self.pool1(x[:, -1])
        return last.reshape(b, -1)


class _DdclStepCnnEncoder(nn.Module):
    """Center-step Conv2D audio encoder recreating DDCL's ``DDC + CNN`` ablation.

    Args:
        out_channels: Channel sizes ``(c0, c1)`` for the two Conv2D layers.
    """

    def __init__(self, out_channels: tuple[int, int] = (16, 32)) -> None:
        super().__init__()
        c0, c1 = int(out_channels[0]), int(out_channels[1])
        self.conv0 = nn.Conv2d(constants.MEL_N_CHANNELS, c0, kernel_size=(3, 3))
        self.pool0 = nn.MaxPool2d(kernel_size=(1, 3), stride=(1, 3))
        self.conv1 = nn.Conv2d(c0, c1, kernel_size=(3, 3))
        self.pool1 = nn.MaxPool2d(kernel_size=(1, 3), stride=(1, 3))
        _init_module(self.conv0)
        _init_module(self.conv1)

    def forward(self, center_window: torch.Tensor) -> torch.Tensor:
        """Encode ``(B, win, 80, 3)`` into flattened feature vector ``(B, D)``.

        Args:
            center_window: Center-step mel window ``(B, win, 80, 3)``.

        Returns:
            Flattened CNN feature tensor ``(B, D)``.
        """
        x = center_window.permute(0, 3, 1, 2).contiguous()
        x = self.pool0(nn_func.leaky_relu(self.conv0(x), negative_slope=0.3))
        x = self.pool1(nn_func.leaky_relu(self.conv1(x), negative_slope=0.3))
        return x.reshape(int(x.shape[0]), -1)


class _DdclStepMertBranch(nn.Module):
    """Branched LSTM encoder over ``K`` step-aligned MERT windows ``(B, K, W, D)``.

    Splits each step's window into pre-onset and post-onset halves to preserve
    attack-vs-sustain cues critical for hold notes before running a 2-layer LSTM.

    Args:
        feature_dim: Per-frame MERT embedding dimension.
        hidden_dim: Hidden size of the branch LSTM.
        dropout: Dropout rate on projected MERT features and LSTM outputs.
    """

    def __init__(
        self,
        feature_dim: int,
        hidden_dim: int = 256,
        dropout: float = 0.2,
    ) -> None:
        super().__init__()
        self.norm = itgpt_tx.ItgptRmsNorm(feature_dim)
        self.proj = nn.Linear(feature_dim * 2, hidden_dim)
        self.in_drop = nn.Dropout(float(dropout))
        self.lstm = nn.LSTM(
            hidden_dim,
            hidden_dim,
            num_layers=2,
            batch_first=True,
            dropout=float(dropout),
        )
        self.out_drop = nn.Dropout(float(dropout))
        _init_module(self.proj)

    def forward(self, audio_seq: torch.Tensor) -> torch.Tensor:
        """Pool pre/post halves of each step's MERT window and run a 2-layer LSTM.

        Supports both raw ``(B, K, W, D)`` step windows and pre-pooled
        ``(B, K, 2, D)`` ``[pre_mean, post_mean]`` tensors.

        Args:
            audio_seq: Step-aligned MERT windows ``(B, K, W, D)`` or pre-pooled
                ``(B, K, 2, D)``.

        Returns:
            Final LSTM hidden state ``(B, hidden_dim)``.
        """
        if audio_seq.size(2) == 2:
            pre_mean = audio_seq[:, :, 0, :]
            post_mean = audio_seq[:, :, 1, :]
        else:
            mid = audio_seq.size(2) // 2
            pre_mean = audio_seq[:, :, : mid + 1, :].mean(dim=2)
            post_mean = audio_seq[:, :, mid:, :].mean(dim=2)
        pooled = torch.cat([self.norm(pre_mean), self.norm(post_mean)], dim=-1)
        x = self.in_drop(nn_func.gelu(self.proj(pooled)))
        out, _ = _run_lstm(self.lstm, x)
        return self.out_drop(out[:, -1, :])


class _DdclFutureRhythmBranch(nn.Module):
    """LSTM encoder over ``K`` future placement rhythm steps ``[t+K-1 .. t]``.

    Args:
        in_dim: Number of rhythm scalar features per future step (``3``).
        hidden_dim: Hidden width of the future-rhythm branch.
        dropout: Dropout rate on projected features and LSTM output.
    """

    def __init__(
        self,
        in_dim: int = constants.DDCL_FUTURE_RHYTHM_DIM,
        hidden_dim: int = 64,
        dropout: float = 0.2,
    ) -> None:
        super().__init__()
        self.proj = nn.Linear(int(in_dim), int(hidden_dim))
        self.in_drop = nn.Dropout(float(dropout))
        self.lstm = nn.LSTM(
            int(hidden_dim),
            int(hidden_dim),
            num_layers=1,
            batch_first=True,
        )
        self.out_drop = nn.Dropout(float(dropout))
        _init_module(self.proj)

    def forward(self, future_rhythm: torch.Tensor) -> torch.Tensor:
        """Encode ``(B, K, 3)`` future rhythm scalars into ``(B, hidden_dim)``.

        Args:
            future_rhythm: Future rhythm sequence ``(B, K, 3)`` ending at step ``t``.

        Returns:
            Final LSTM hidden state ``(B, hidden_dim)``.
        """
        x = self.in_drop(nn_func.gelu(self.proj(future_rhythm.float())))
        out, _ = _run_lstm(self.lstm, x)
        return self.out_drop(out[:, -1, :])


class BidirectionalAudioRhythmEncoder(nn.Module):
    """Two-layer bidirectional Transformer over non-autoregressive audio/rhythm aux.

    Strictly processes ``audio_aux_indices`` (excluding arrow, hold-state,
    panel-recency, foot-stance, and motif label inputs) plus optional
    step-audio features so future audio/rhythm context is fused causally into
    decoder steps with zero label leakage.

    Args:
        audio_aux_dim: Width of ``aux[..., audio_aux_indices]``.
        d_model: Hidden width of the bidirectional Transformer layers.
        n_heads: Attention head count (auto-adjusted to divide ``d_model``).
        n_layers: Number of bidirectional Transformer blocks (default ``2``).
        dropout: Dropout probability.
        context_len: Reference maximum distance for T5 relative bias.
        extra_feat_dim: Optional per-step audio feature width fused at input.
    """

    def __init__(
        self,
        *,
        audio_aux_dim: int,
        d_model: int = 128,
        n_heads: int = 4,
        n_layers: int = 2,
        dropout: float = 0.1,
        context_len: int = 500,
        extra_feat_dim: int = 0,
    ) -> None:
        super().__init__()
        self.audio_aux_dim = max(1, int(audio_aux_dim))
        self.d_model = max(16, int(d_model))
        heads = max(1, min(int(n_heads), self.d_model))
        while self.d_model % heads != 0:
            heads -= 1
        self.n_heads = heads
        self.n_layers = max(1, int(n_layers))

        self.aux_enc = _BucketedAuxEncoder(
            self.audio_aux_dim, self.d_model, float(dropout)
        )
        self.extra_proj: nn.Linear | None = (
            nn.Linear(int(extra_feat_dim), self.d_model)
            if int(extra_feat_dim) > 0
            else None
        )
        if self.extra_proj is not None:
            _init_module(self.extra_proj)
        self.in_norm = nn.LayerNorm(self.d_model)
        self.in_drop = nn.Dropout(float(dropout))
        self.blocks = nn.ModuleList(
            [
                _FiLMTransformerBlock(
                    self.d_model,
                    self.n_heads,
                    float(dropout),
                    is_causal=False,
                    use_film=True,
                    max_len=max(2048, int(context_len)),
                )
                for _ in range(self.n_layers)
            ]
        )
        self.out_norm = nn.LayerNorm(self.d_model)

    def forward(
        self,
        audio_aux: torch.Tensor,
        *,
        extra_audio_feat: torch.Tensor | None = None,
        valid_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Encode non-autoregressive step audio/rhythm features ``(B, L, D)``.

        Args:
            audio_aux: Sliced non-autoregressive aux tensor ``(B, L, A_aud)``.
            extra_audio_feat: Optional step-audio representation ``(B, L, D_ext)``.
            valid_mask: Optional boolean validity mask ``(B, L)``.

        Returns:
            Encoded audio-rhythm context ``(B, L, d_model)``.
        """
        cond = self.aux_enc(audio_aux)
        h = cond
        if self.extra_proj is not None and extra_audio_feat is not None:
            h = h + self.extra_proj(extra_audio_feat.to(h.dtype))
        h = self.in_drop(self.in_norm(h))
        for block in self.blocks:
            h = block(h, cond, valid_mask=valid_mask)
        return self.out_norm(h)


def _match_audio_dtype(audio: torch.Tensor, target_dtype: torch.dtype) -> torch.Tensor:
    """Promote mismatched audio tensors outside autocast without breaking fp16 H2D.

    Args:
        audio: Input audio tensor.
        target_dtype: Reference tensor dtype to match outside autocast.

    Returns:
        Audio tensor with compatible floating dtype.
    """
    dev_type = (
        audio.device.type
        if audio.device.type in ("cuda", "cpu", "tpu", "xla")
        else "cpu"
    )
    if torch.is_autocast_enabled(dev_type):
        if dev_type != "cuda" and audio.dtype == torch.float16:
            return audio.to(dtype=torch.get_autocast_dtype(dev_type))
        return audio
    if audio.dtype == target_dtype:
        return audio
    return audio.to(dtype=target_dtype)


def _precompute_ddcl_audio_features(
    module: Any,
    *,
    past_audio_seq: torch.Tensor | None = None,
    future_audio_seq: torch.Tensor | None = None,
    future_rhythm_seq: torch.Tensor | None = None,
    step_dtype: torch.dtype = torch.float32,
    chunk_size: int = 256,
) -> dict[str, torch.Tensor]:
    """Precompute chunked CNN/Mel/MERT/future-rhythm DDCL branch features."""
    out: dict[str, torch.Tensor] = {}
    cs = max(1, int(chunk_size))
    if module.cnn_encoder is not None:
        if past_audio_seq is None:
            raise ValueError("past_audio_seq is required when cnn_encoder is active")
        b, max_n = int(past_audio_seq.shape[0]), int(past_audio_seq.shape[1])
        chunks: list[torch.Tensor] = []
        for s0 in range(0, max_n, cs):
            s1 = min(max_n, s0 + cs)
            center = past_audio_seq[:, s0:s1, -1].flatten(0, 1)
            chunks.append(
                module.cnn_encoder(_match_audio_dtype(center, step_dtype)).view(
                    b, s1 - s0, -1
                )
            )
        out["cnn_feat"] = (
            torch.cat(chunks, dim=1)
            if chunks
            else past_audio_seq.new_empty((b, 0, 0), dtype=step_dtype)
        )
    elif module.past_branch is not None and module.future_branch is not None:
        if past_audio_seq is None or future_audio_seq is None:
            raise ValueError(
                "past_audio_seq and future_audio_seq are required for audio branches"
            )
        b, max_n = int(past_audio_seq.shape[0]), int(past_audio_seq.shape[1])
        p_chunks: list[torch.Tensor] = []
        f_chunks: list[torch.Tensor] = []
        for s0 in range(0, max_n, cs):
            s1 = min(max_n, s0 + cs)
            ln = s1 - s0
            p_chunks.append(
                module.past_branch(
                    _match_audio_dtype(
                        past_audio_seq[:, s0:s1].flatten(0, 1), step_dtype
                    )
                ).view(b, ln, -1)
            )
            f_chunks.append(
                module.future_branch(
                    _match_audio_dtype(
                        future_audio_seq[:, s0:s1].flatten(0, 1), step_dtype
                    )
                ).view(b, ln, -1)
            )
        out["past_feat"] = (
            torch.cat(p_chunks, dim=1)
            if p_chunks
            else past_audio_seq.new_empty((b, 0, 0), dtype=step_dtype)
        )
        out["future_feat"] = (
            torch.cat(f_chunks, dim=1)
            if f_chunks
            else future_audio_seq.new_empty((b, 0, 0), dtype=step_dtype)
        )
    if module.future_rhythm_branch is not None:
        if future_rhythm_seq is None:
            raise ValueError(
                "future_rhythm_seq is required when use_future_rhythm=True"
            )
        b, max_n = int(future_rhythm_seq.shape[0]), int(future_rhythm_seq.shape[1])
        r_chunks = [
            module.future_rhythm_branch(
                future_rhythm_seq[:, s0 : min(max_n, s0 + cs)].flatten(0, 1)
            ).view(b, min(max_n, s0 + cs) - s0, -1)
            for s0 in range(0, max_n, cs)
        ]
        out["rhythm_feat"] = (
            torch.cat(r_chunks, dim=1)
            if r_chunks
            else future_rhythm_seq.new_empty((b, 0, 0), dtype=step_dtype)
        )
    return out


class DdclSelectionModel(nn.Module):
    """Paper-faithful DDCL step selector (`omalley2025ddcl` §5.3).

    Combines a 2-layer 256-unit LSTM over 64 previous steps with two branched
    ConvLSTM2d (8, 16) encoders over 8 past and 8 future step audio windows,
    followed by ``FC(512) -> LeakyReLU(0.3) -> Drop(0.5) -> FC(256) -> 256``.
    Also supports ``use_cnn_audio=True`` (``DDC + CNN``) and ``audio_type="mert"``.

    Attributes:
        bag_table: Registered buffer holding the ``(258, 17)`` bag-of-arrows table.
        audio_aux_idx: Non-persistent buffer of non-autoregressive aux indices.

    Args:
        aux_dim: Per-step scalar aux dimension.
        audio_feature_type: ``"mel"``, ``"mert"``, or ``"none"``.
        audio_radius: Step audio frame radius (``7`` -> 15 frames).
        lstm_units: History LSTM width (paper: ``256``).
        lstm_layers: History LSTM depth (paper: ``2``).
        lstm_dropout: Dropout after history LSTM (paper: ``0.2``).
        convlstm_filters: ConvLSTM channel sizes (paper: ``(8, 16)``).
        fc_dims: Fusion MLP hidden sizes (paper: ``(512, 256)``).
        fc_dropout: Fusion MLP dropout (paper: ``0.5``).
        use_bag_of_arrows: Use 17-dim bag-of-arrows token encoding.
        use_cnn_audio: Use center-step CNN instead of branched ConvLSTM.
        use_future_rhythm: Fuse a dedicated future-rhythm branch over ``K``
            future placement steps.
        use_target_aux_skip: Project target-step ``aux[:, -1, :]`` directly
            into the fusion MLP so motif, accent, and hold-state cues bypass
            the LSTM bottleneck.
        target_aux_skip_dim: Hidden width of the target-aux skip projection
            (default ``64``).
        use_motif_v3_attention: Enable Motif v3 multi-candidate cross-attention.
        use_motif_v3_pointer_copy: Enable Motif v3 causal K4 pointer-copy gate.
        motif_v3_dim: Hidden width inside :class:`MotifV3CandidateHead`.
        motif_v3_cand_dim: Per-candidate input feature width for Motif v3.
        use_biaudio_encoder: Enable bidirectional Transformer over
            ``audio_aux_indices`` fused at target step into the fusion MLP.
        biaudio_layers: Layer count for the bidirectional audio-rhythm encoder.
        audio_aux_indices: Non-autoregressive aux column indices.
        mtp_horizons: Optional number of auxiliary multi-token prediction heads
            ``t+1 .. t+K`` (``0`` disables).
        use_k4_equivariant_head: Replace dense ``Linear(fc1, 256)`` heads with
            orbit-shared :class:`K4EquivariantHead` (default ``False``).
        use_causal_song_memory: Enable causal window memory attention + K4
            pointer-copy logit bias over steps ``0 .. ctx - 2`` (default
            ``False``).
        causal_song_memory_dim: Hidden width inside
            :class:`FullSongCausalMemoryHead` (default ``64``).
    """

    bag_table: torch.Tensor
    audio_aux_idx: torch.Tensor

    def __init__(
        self,
        *,
        aux_dim: int,
        audio_feature_type: str = constants.AUDIO_TYPE_MEL,
        audio_radius: int = constants.DDCL_AUDIO_RADIUS,
        lstm_units: int = 256,
        lstm_layers: int = 2,
        lstm_dropout: float = 0.2,
        convlstm_filters: tuple[int, int] = (8, 16),
        fc_dims: tuple[int, int] = (512, 256),
        fc_dropout: float = 0.5,
        use_bag_of_arrows: bool = True,
        use_cnn_audio: bool = False,
        use_future_rhythm: bool = False,
        use_target_aux_skip: bool = False,
        target_aux_skip_dim: int = 64,
        mert_dim: int = constants.MERT_DIM,
        mert_hidden_dim: int = 256,
        use_motif_v3_attention: bool = False,
        use_motif_v3_pointer_copy: bool = False,
        motif_v3_dim: int = 64,
        motif_v3_cand_dim: int = constants.MOTIF_V3_CAND_DIM,
        use_biaudio_encoder: bool = False,
        biaudio_layers: int = 2,
        audio_aux_indices: tuple[int, ...] | None = None,
        mtp_horizons: int = 0,
        use_k4_equivariant_head: bool = False,
        use_causal_song_memory: bool = False,
        causal_song_memory_dim: int = 64,
    ) -> None:
        super().__init__()
        self.aux_dim = int(aux_dim)
        self.audio_feature_type = str(audio_feature_type)
        self.audio_radius = int(audio_radius)
        self.lstm_units = int(lstm_units)
        self.use_bag_of_arrows = bool(use_bag_of_arrows)
        self.use_cnn_audio = bool(use_cnn_audio)
        self.use_future_rhythm = bool(use_future_rhythm)
        self.use_target_aux_skip = bool(use_target_aux_skip)
        self.target_aux_skip_dim = int(target_aux_skip_dim)
        self.use_motif_v3_attention = bool(use_motif_v3_attention)
        self.use_motif_v3_pointer_copy = bool(use_motif_v3_pointer_copy)
        self.use_biaudio_encoder = bool(use_biaudio_encoder)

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

        if self.use_bag_of_arrows:
            self.register_buffer(
                "bag_table",
                torch.from_numpy(constants.BAG_OF_ARROWS_TABLE.copy()),
                persistent=False,
            )
            self.token_emb: nn.Embedding | None = None
            tok_dim = constants.BAG_OF_ARROWS_DIM
        else:
            self.register_buffer("bag_table", torch.empty(0), persistent=False)
            self.token_emb = nn.Embedding(constants.VOCAB_SIZE, self.lstm_units)
            tok_dim = self.lstm_units

        self.step_lstm = nn.LSTM(
            input_size=tok_dim + self.aux_dim,
            hidden_size=self.lstm_units,
            num_layers=int(lstm_layers),
            batch_first=True,
            dropout=float(lstm_dropout) if int(lstm_layers) > 1 else 0.0,
        )
        self.step_drop = nn.Dropout(float(lstm_dropout))

        win_len = 2 * self.audio_radius + 1
        self.past_branch: nn.Module | None = None
        self.future_branch: nn.Module | None = None
        self.cnn_encoder: nn.Module | None = None

        if self.audio_feature_type == constants.AUDIO_TYPE_MEL:
            h_after = win_len - 4  # two valid (3,3) convs reduce height by 4
            w_after = ((constants.MEL_N_MELS - 2) // 3 - 2) // 3  # 80->78->26->24->8
            if self.use_cnn_audio:
                self.cnn_encoder = _DdclStepCnnEncoder((16, 32))
                audio_flat_dim = 32 * h_after * w_after
            else:
                self.past_branch = _DdclStepMelBranch(convlstm_filters)
                self.future_branch = _DdclStepMelBranch(convlstm_filters)
                audio_flat_dim = 2 * int(convlstm_filters[1]) * h_after * w_after
        elif self.audio_feature_type == constants.AUDIO_TYPE_MERT:
            eff_mert_dim = int(mert_dim)
            eff_mert_hidden = int(mert_hidden_dim)
            self.past_branch = _DdclStepMertBranch(
                eff_mert_dim, hidden_dim=eff_mert_hidden, dropout=float(lstm_dropout)
            )
            self.future_branch = _DdclStepMertBranch(
                eff_mert_dim, hidden_dim=eff_mert_hidden, dropout=float(lstm_dropout)
            )
            audio_flat_dim = 2 * eff_mert_hidden
        else:
            audio_flat_dim = 0

        self.future_rhythm_branch: _DdclFutureRhythmBranch | None = None
        future_rhythm_dim = 0
        if self.use_future_rhythm:
            self.future_rhythm_branch = _DdclFutureRhythmBranch(
                constants.DDCL_FUTURE_RHYTHM_DIM,
                hidden_dim=64,
                dropout=float(lstm_dropout),
            )
            future_rhythm_dim = 64

        self.target_aux_proj: nn.Linear | None = None
        self.target_aux_drop: nn.Dropout | None = None
        target_aux_dim = 0
        if self.use_target_aux_skip:
            target_aux_dim = self.target_aux_skip_dim
            self.target_aux_proj = nn.Linear(self.aux_dim, target_aux_dim)
            self.target_aux_drop = nn.Dropout(float(lstm_dropout))
            _init_module(self.target_aux_proj)

        self.biaudio_encoder: BidirectionalAudioRhythmEncoder | None = None
        self.biaudio_drop: nn.Dropout | None = None
        biaudio_dim = 0
        if self.use_biaudio_encoder:
            biaudio_dim = 64
            self.biaudio_encoder = BidirectionalAudioRhythmEncoder(
                audio_aux_dim=len(resolved_audio_aux),
                d_model=biaudio_dim,
                n_heads=4,
                n_layers=int(biaudio_layers),
                dropout=float(lstm_dropout),
            )
            self.biaudio_drop = nn.Dropout(float(lstm_dropout))

        fc0, fc1 = int(fc_dims[0]), int(fc_dims[1])
        self.fc0 = nn.Linear(
            self.lstm_units
            + audio_flat_dim
            + future_rhythm_dim
            + target_aux_dim
            + biaudio_dim,
            fc0,
        )
        self.drop0 = nn.Dropout(float(fc_dropout))
        self.fc1 = nn.Linear(fc0, fc1)
        self.drop1 = nn.Dropout(float(fc_dropout))
        self.motif_v3_head: MotifV3CandidateHead | None = (
            MotifV3CandidateHead(
                hidden_dim=fc1,
                cand_dim=int(motif_v3_cand_dim),
                v3_dim=int(motif_v3_dim),
                dropout=min(0.2, float(fc_dropout)),
                use_attention=self.use_motif_v3_attention,
                use_pointer_copy=self.use_motif_v3_pointer_copy,
            )
            if (self.use_motif_v3_attention or self.use_motif_v3_pointer_copy)
            else None
        )
        self.use_k4_equivariant_head = bool(use_k4_equivariant_head)
        if not self.use_k4_equivariant_head:
            self.head: nn.Module = nn.Linear(fc1, constants.N_ARROW_CLASSES)
            for layer in (self.fc0, self.fc1, self.head):
                _init_module(layer)
        else:
            for layer in (self.fc0, self.fc1):
                _init_module(layer)
            self.head = _make_arrow_head(fc1, use_k4=True)
        self.mtp_horizons = max(0, int(mtp_horizons))
        self.mtp_heads: nn.ModuleList | None = None
        if self.mtp_horizons > 0:
            self.mtp_heads = nn.ModuleList(
                [
                    _make_arrow_head(fc1, use_k4=self.use_k4_equivariant_head)
                    for _ in range(self.mtp_horizons)
                ]
            )
        self.use_causal_song_memory = bool(use_causal_song_memory)
        self.causal_song_memory_proj: nn.Linear | None = None
        self.causal_song_memory_head: FullSongCausalMemoryHead | None = None
        if self.use_causal_song_memory:
            self.causal_song_memory_proj = nn.Linear(self.lstm_units, fc1)
            _init_module(self.causal_song_memory_proj)
            self.causal_song_memory_head = FullSongCausalMemoryHead(
                hidden_dim=fc1,
                audio_rhythm_dim=len(resolved_audio_aux) + biaudio_dim,
                mem_dim=int(causal_song_memory_dim),
                n_heads=4,
                dropout=min(0.2, float(fc_dropout)),
            )

    def _embed_tokens(self, prev_tokens: torch.Tensor) -> torch.Tensor:
        toks = prev_tokens.to(torch.long).clamp(0, constants.VOCAB_SIZE - 1)
        if self.use_bag_of_arrows:
            return nn_func.embedding(toks, self.bag_table)
        assert self.token_emb is not None
        return self.token_emb(toks)

    def encode_biaudio_context(
        self,
        aux: torch.Tensor,
        *,
        valid_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Encode non-autoregressive audio-rhythm aux context ``(B, L, 64)``.

        Strictly slices ``audio_aux_idx`` (never arrow, hold, panel-recency,
        foot-stance, or motif label inputs).

        Args:
            aux: Per-step auxiliary tensor ``(B, L, aux_dim)``.
            valid_mask: Optional boolean validity mask ``(B, L)``.

        Returns:
            Encoded context tensor ``(B, L, 64)``.
        """
        assert self.biaudio_encoder is not None
        aux_for_audio = (
            aux.index_select(-1, self.audio_aux_idx) if self._slice_audio_aux else aux
        )
        return self.biaudio_encoder(aux_for_audio, valid_mask=valid_mask)

    def precompute_freerun_audio_features(
        self,
        *,
        past_audio_seq: torch.Tensor | None = None,
        future_audio_seq: torch.Tensor | None = None,
        future_rhythm_seq: torch.Tensor | None = None,
        step_dtype: torch.dtype = torch.float32,
        chunk_size: int = 256,
    ) -> dict[str, torch.Tensor]:
        """Precompute full-song DDCL audio/rhythm branch embeddings in chunks."""
        return _precompute_ddcl_audio_features(
            self,
            past_audio_seq=past_audio_seq,
            future_audio_seq=future_audio_seq,
            future_rhythm_seq=future_rhythm_seq,
            step_dtype=step_dtype,
            chunk_size=chunk_size,
        )

    def _resolve_target_steps(
        self,
        *,
        past_audio: torch.Tensor | None,
        future_rhythm: torch.Tensor | None,
        motif_cand_feats: torch.Tensor | None,
        target_steps: int | None,
        precomputed_audio_feats: dict[str, torch.Tensor] | None = None,
    ) -> int:
        if target_steps is not None:
            k_tgt = int(target_steps)
            if k_tgt < 1:
                raise ValueError(f"target_steps must be >= 1, got {k_tgt}")
            return k_tgt
        if precomputed_audio_feats is not None:
            for feat_t in precomputed_audio_feats.values():
                if feat_t.ndim >= 3:
                    return int(feat_t.shape[1])
        if past_audio is not None:
            single_ndim = (
                5 if self.audio_feature_type == constants.AUDIO_TYPE_MEL else 4
            )
            if past_audio.ndim > single_ndim:
                return int(past_audio.shape[1])
        if future_rhythm is not None and future_rhythm.ndim >= 4:
            return int(future_rhythm.shape[1])
        if motif_cand_feats is not None and motif_cand_feats.ndim >= 4:
            return int(motif_cand_feats.shape[1])
        return 1

    def _causal_memory_audio_rhythm(
        self, aux: torch.Tensor, bi_ctx: torch.Tensor | None
    ) -> torch.Tensor:
        aux_for_mem = (
            aux.index_select(-1, self.audio_aux_idx) if self._slice_audio_aux else aux
        )
        return (
            torch.cat([aux_for_mem, bi_ctx.to(aux_for_mem.dtype)], dim=-1)
            if bi_ctx is not None
            else aux_for_mem
        )

    def _forward_multi_target(
        self,
        *,
        prev_tokens: torch.Tensor,
        aux: torch.Tensor,
        step_out: torch.Tensor,
        bi_ctx: torch.Tensor | None,
        valid_m: torch.Tensor | None,
        k_tgt: int,
        past_audio: torch.Tensor | None,
        future_audio: torch.Tensor | None,
        future_rhythm: torch.Tensor | None,
        precomputed_audio_feats: dict[str, torch.Tensor] | None,
        motif_cand_feats: torch.Tensor | None,
        motif_cand_targets: torch.Tensor | None,
        motif_cand_valid: torch.Tensor | None,
        return_future: bool,
    ) -> dict[str, Any]:
        b = int(prev_tokens.shape[0])
        bk = b * k_tgt
        step_vec = self.step_drop(step_out[:, -k_tgt:, :]).reshape(bk, -1)
        # Keep branch outputs in named locals and concatenate once so Dynamo does
        # not guard on intermediate Python list mutations across sub-branches.
        cnn_feat: torch.Tensor | None = None
        past_feat: torch.Tensor | None = None
        future_feat: torch.Tensor | None = None
        if self.cnn_encoder is not None:
            if (
                precomputed_audio_feats is not None
                and "cnn_feat" in precomputed_audio_feats
            ):
                cnn_feat = (
                    precomputed_audio_feats["cnn_feat"].flatten(0, 1).to(step_vec.dtype)
                )
            else:
                assert past_audio is not None
                center = past_audio[:, :, -1].flatten(0, 1)
                cnn_feat = self.cnn_encoder(_match_audio_dtype(center, aux.dtype))
        elif self.past_branch is not None and self.future_branch is not None:
            if (
                precomputed_audio_feats is not None
                and "past_feat" in precomputed_audio_feats
                and "future_feat" in precomputed_audio_feats
            ):
                past_feat = (
                    precomputed_audio_feats["past_feat"]
                    .flatten(0, 1)
                    .to(step_vec.dtype)
                )
                future_feat = (
                    precomputed_audio_feats["future_feat"]
                    .flatten(0, 1)
                    .to(step_vec.dtype)
                )
            else:
                assert past_audio is not None and future_audio is not None
                past_feat = self.past_branch(
                    _match_audio_dtype(past_audio.flatten(0, 1), aux.dtype)
                )
                future_feat = self.future_branch(
                    _match_audio_dtype(future_audio.flatten(0, 1), aux.dtype)
                )
        rhythm_feat: torch.Tensor | None = None
        if self.future_rhythm_branch is not None:
            if (
                precomputed_audio_feats is not None
                and "rhythm_feat" in precomputed_audio_feats
            ):
                rhythm_feat = (
                    precomputed_audio_feats["rhythm_feat"]
                    .flatten(0, 1)
                    .to(step_vec.dtype)
                )
            else:
                assert future_rhythm is not None
                rhythm_feat = self.future_rhythm_branch(future_rhythm.flatten(0, 1))
        target_aux_feat: torch.Tensor | None = None
        if self.target_aux_proj is not None and self.target_aux_drop is not None:
            target_aux_feat = self.target_aux_drop(
                nn_func.gelu(self.target_aux_proj(aux[:, -k_tgt:, :].reshape(bk, -1)))
            )
        bi_feat: torch.Tensor | None = None
        if bi_ctx is not None and self.biaudio_drop is not None:
            bi_feat = self.biaudio_drop(
                bi_ctx[:, -k_tgt:, :].reshape(bk, -1).to(step_vec.dtype)
            )

        fused = torch.cat(
            [
                feat
                for feat in (
                    step_vec,
                    cnn_feat,
                    past_feat,
                    future_feat,
                    rhythm_feat,
                    target_aux_feat,
                    bi_feat,
                )
                if feat is not None
            ],
            dim=-1,
        )
        h_flat = self.drop0(nn_func.leaky_relu(self.fc0(fused), negative_slope=0.3))
        h_flat = self.drop1(nn_func.leaky_relu(self.fc1(h_flat), negative_slope=0.3))
        h_k = h_flat.view(b, k_tgt, -1)
        future_logits = (
            [m_head(h_k).float() for m_head in self.mtp_heads]
            if (return_future and self.mtp_heads is not None)
            else []
        )
        copy_delta: torch.Tensor | None = None
        if self.motif_v3_head is not None and motif_cand_feats is not None:
            h_k, copy_delta = self.motif_v3_head(
                h_k,
                motif_cand_feats,
                motif_cand_targets,
                motif_cand_valid,
            )
        if (
            self.causal_song_memory_head is not None
            and self.causal_song_memory_proj is not None
        ):
            if valid_m is None:
                valid_m = prev_tokens != constants.BLANK_TOKEN_ID
            past_mem_h = self.drop1(
                nn_func.leaky_relu(
                    self.causal_song_memory_proj(self.step_drop(step_out[:, :-1, :])),
                    negative_slope=0.3,
                )
            )
            h_seq = torch.cat([past_mem_h, h_k[:, -1:, :]], dim=1)
            aud_for_mem = self._causal_memory_audio_rhythm(aux, bi_ctx)
            h_mem, mem_copy_delta, _ = self.causal_song_memory_head(
                h_seq,
                aud_for_mem,
                prev_tokens,
                valid_mask=valid_m,
                query_last_n=k_tgt,
                query_h=h_k,
            )
            h_k = h_mem
            copy_delta = (
                mem_copy_delta if copy_delta is None else (copy_delta + mem_copy_delta)
            )
        logits = self.head(h_k).float()
        if copy_delta is not None:
            logits = logits + copy_delta
        res: dict[str, Any] = {"logits": logits}
        if return_future and self.mtp_heads is not None:
            res["future_logits"] = future_logits
        return res

    def forward(
        self,
        prev_tokens: torch.Tensor,
        aux: torch.Tensor,
        *,
        past_audio: torch.Tensor | None = None,
        future_audio: torch.Tensor | None = None,
        future_rhythm: torch.Tensor | None = None,
        precomputed_audio_feats: dict[str, torch.Tensor] | None = None,
        biaudio_ctx: torch.Tensor | None = None,
        motif_cand_feats: torch.Tensor | None = None,
        motif_cand_targets: torch.Tensor | None = None,
        motif_cand_valid: torch.Tensor | None = None,
        return_future: bool = False,
        target_steps: int | None = None,
    ) -> dict[str, Any]:
        """Predict 256-class logits for single-step or trailing-``K`` DDCL batches.

        Args:
            prev_tokens: Step history tokens ``(B, ctx)``.
            aux: History rhythm features ``(B, ctx, aux_dim)``.
            past_audio: Optional ``(B, s, win, ...)`` (or ``(B, K, s, win, ...)``
                for ``K > 1``) ending at target step(s).
            future_audio: Optional ``(B, s, win, ...)`` (or ``(B, K, s, win, ...)``)
                reversed ending at target step(s).
            future_rhythm: Optional ``(B, s, 3)`` (or ``(B, K, s, 3)``) future
                rhythm scalars when ``use_future_rhythm=True``.
            precomputed_audio_feats: Optional dict of precomputed branch outputs
                (``(B, D)`` for ``K == 1`` or ``(B, K, D)`` for ``K > 1``).
            biaudio_ctx: Optional pre-encoded bidirectional audio-rhythm context
                ``(B, ctx, 64)``.
            motif_cand_feats: Optional Motif v3 candidate tensor ``(B, K_m, 55)``
                (or ``(B, K, K_m, 55)``).
            motif_cand_targets: Optional Motif v3 K4 target tensor
                ``(B, K_m, 4)`` (or ``(B, K, K_m, 4)``).
            motif_cand_valid: Optional Motif v3 candidate mask ``(B, K_m)``
                (or ``(B, K, K_m)``).
            return_future: Include ``future_logits`` list when ``mtp_horizons > 0``.
            target_steps: Optional explicit trailing target count ``K``.

        Returns:
            Dict containing ``logits`` of shape ``(B, 256)`` when ``K == 1`` or
            ``(B, K, 256)`` when ``K > 1``.
        """
        k_tgt = self._resolve_target_steps(
            past_audio=past_audio,
            future_rhythm=future_rhythm,
            motif_cand_feats=motif_cand_feats,
            target_steps=target_steps,
            precomputed_audio_feats=precomputed_audio_feats,
        )
        if k_tgt > int(prev_tokens.shape[1]):
            raise ValueError(
                f"target_steps ({k_tgt}) cannot exceed context length {prev_tokens.shape[1]}"
            )

        tok_feat = self._embed_tokens(prev_tokens).to(aux.dtype)
        step_in = torch.cat([tok_feat, aux], dim=-1)
        step_out, _ = _run_lstm(self.step_lstm, step_in)

        bi_ctx: torch.Tensor | None = None
        valid_m: torch.Tensor | None = None
        if self.biaudio_encoder is not None and self.biaudio_drop is not None:
            valid_m = prev_tokens != constants.BLANK_TOKEN_ID
            bi_ctx = (
                biaudio_ctx[:, : int(prev_tokens.shape[1]), :]
                if biaudio_ctx is not None
                else self.encode_biaudio_context(aux, valid_mask=valid_m)
            )

        if k_tgt > 1:
            return self._forward_multi_target(
                prev_tokens=prev_tokens,
                aux=aux,
                step_out=step_out,
                bi_ctx=bi_ctx,
                valid_m=valid_m,
                k_tgt=k_tgt,
                past_audio=past_audio,
                future_audio=future_audio,
                future_rhythm=future_rhythm,
                precomputed_audio_feats=precomputed_audio_feats,
                motif_cand_feats=motif_cand_feats,
                motif_cand_targets=motif_cand_targets,
                motif_cand_valid=motif_cand_valid,
                return_future=return_future,
            )

        step_vec = self.step_drop(step_out[:, -1, :])

        parts = [step_vec]
        if self.cnn_encoder is not None:
            if (
                precomputed_audio_feats is not None
                and "cnn_feat" in precomputed_audio_feats
            ):
                parts.append(precomputed_audio_feats["cnn_feat"].to(step_vec.dtype))
            else:
                assert past_audio is not None
                parts.append(
                    self.cnn_encoder(_match_audio_dtype(past_audio[:, -1], aux.dtype))
                )
        elif self.past_branch is not None and self.future_branch is not None:
            if (
                precomputed_audio_feats is not None
                and "past_feat" in precomputed_audio_feats
                and "future_feat" in precomputed_audio_feats
            ):
                parts.append(precomputed_audio_feats["past_feat"].to(step_vec.dtype))
                parts.append(precomputed_audio_feats["future_feat"].to(step_vec.dtype))
            else:
                assert past_audio is not None and future_audio is not None
                parts.append(
                    self.past_branch(_match_audio_dtype(past_audio, aux.dtype))
                )
                parts.append(
                    self.future_branch(_match_audio_dtype(future_audio, aux.dtype))
                )
        if self.future_rhythm_branch is not None:
            if (
                precomputed_audio_feats is not None
                and "rhythm_feat" in precomputed_audio_feats
            ):
                parts.append(precomputed_audio_feats["rhythm_feat"].to(step_vec.dtype))
            else:
                assert future_rhythm is not None
                parts.append(self.future_rhythm_branch(future_rhythm))
        if self.target_aux_proj is not None and self.target_aux_drop is not None:
            parts.append(
                self.target_aux_drop(nn_func.gelu(self.target_aux_proj(aux[:, -1, :])))
            )
        if bi_ctx is not None and self.biaudio_drop is not None:
            parts.append(self.biaudio_drop(bi_ctx[:, -1, :].to(step_vec.dtype)))

        fused = torch.cat(parts, dim=-1)
        h = self.drop0(nn_func.leaky_relu(self.fc0(fused), negative_slope=0.3))
        h = self.drop1(nn_func.leaky_relu(self.fc1(h), negative_slope=0.3))
        future_logits = (
            [m_head(h).float() for m_head in self.mtp_heads]
            if (return_future and self.mtp_heads is not None)
            else []
        )
        copy_delta: torch.Tensor | None = None
        if self.motif_v3_head is not None and motif_cand_feats is not None:
            h_v3, copy_delta_v3 = self.motif_v3_head(
                h.unsqueeze(1),
                motif_cand_feats.unsqueeze(1),
                motif_cand_targets.unsqueeze(1)
                if motif_cand_targets is not None
                else None,
                motif_cand_valid.unsqueeze(1) if motif_cand_valid is not None else None,
            )
            h = h_v3[:, 0, :]
            copy_delta = copy_delta_v3[:, 0, :]
        if (
            self.causal_song_memory_head is not None
            and self.causal_song_memory_proj is not None
        ):
            if valid_m is None:
                valid_m = prev_tokens != constants.BLANK_TOKEN_ID
            past_mem_h = self.drop1(
                nn_func.leaky_relu(
                    self.causal_song_memory_proj(self.step_drop(step_out[:, :-1, :])),
                    negative_slope=0.3,
                )
            )
            h_seq = torch.cat([past_mem_h, h.unsqueeze(1)], dim=1)
            aud_for_mem = self._causal_memory_audio_rhythm(aux, bi_ctx)
            h_mem, mem_copy_delta, _ = self.causal_song_memory_head(
                h_seq,
                aud_for_mem,
                prev_tokens,
                valid_mask=valid_m,
                query_last_only=True,
            )
            h = h_mem[:, 0, :]
            mem_bias = mem_copy_delta[:, 0, :]
            copy_delta = mem_bias if copy_delta is None else (copy_delta + mem_bias)
        logits = self.head(h).float()
        if copy_delta is not None:
            logits = logits + copy_delta
        res: dict[str, Any] = {"logits": logits}
        if return_future and self.mtp_heads is not None:
            res["future_logits"] = future_logits
        return res

    def init_freerun_cache(
        self,
        batch_size: int,
        *,
        precomputed_audio_feats: dict[str, torch.Tensor] | None = None,
        biaudio_ctx: torch.Tensor | None = None,
        max_cache_len: int | None = None,
        max_steps: int | None = None,
        static_cache: bool = False,
        device: torch.device | None = None,
        dtype: torch.dtype | None = None,
    ) -> dict[str, Any]:
        """Initialize incremental LSTM, audio, and memory state for DDCL free-run."""
        b = max(1, int(batch_size))
        eff_dev = (
            device
            if device is not None
            else (
                biaudio_ctx.device
                if biaudio_ctx is not None
                else (
                    next(iter(precomputed_audio_feats.values())).device
                    if precomputed_audio_feats
                    else next(self.parameters()).device
                )
            )
        )
        eff_dtype = (
            dtype
            if dtype is not None
            else (
                biaudio_ctx.dtype
                if biaudio_ctx is not None
                else next(self.parameters()).dtype
            )
        )
        lstm_hidden: tuple[torch.Tensor, torch.Tensor] | None = None
        mem_state: Any = None
        if static_cache:
            lstm_dev = cast(torch.device, eff_dev)
            n_layers = int(self.step_lstm.num_layers)
            n_units = int(self.lstm_units)
            lstm_hidden = (
                torch.zeros(
                    (n_layers, b, n_units),
                    device=lstm_dev,
                    dtype=eff_dtype,
                ),
                torch.zeros(
                    (n_layers, b, n_units),
                    device=lstm_dev,
                    dtype=eff_dtype,
                ),
            )
            if self.causal_song_memory_head is not None and max_steps is not None:
                mem_state = self.causal_song_memory_head.init_static_state(
                    b, int(max_steps), device=lstm_dev, dtype=eff_dtype
                )
        return {
            "lstm_hidden": lstm_hidden,
            "mem_state": mem_state,
            "precomputed_audio_feats": precomputed_audio_feats,
            "biaudio_ctx": biaudio_ctx,
            "max_cache_len": max_cache_len,
            "static_cache": bool(static_cache),
        }

    def slice_freerun_cache(
        self, cache: dict[str, Any], active_b: int
    ) -> dict[str, Any]:
        """Slice cached DDCL LSTM, audio, and memory state to ``:active_b``."""
        n = int(active_b)
        lstm_h = cache["lstm_hidden"]
        mem_s = cache["mem_state"]
        paf = cache["precomputed_audio_feats"]
        bi = cache["biaudio_ctx"]
        return {
            "lstm_hidden": (
                (lstm_h[0][:, :n, :].contiguous(), lstm_h[1][:, :n, :].contiguous())
                if lstm_h is not None
                else None
            ),
            "mem_state": _slice_mem_state(mem_s, n),
            "precomputed_audio_feats": (
                {k: v[:n] for k, v in paf.items()} if paf is not None else None
            ),
            "biaudio_ctx": bi[:n] if bi is not None else None,
            "max_cache_len": cache["max_cache_len"],
            "static_cache": bool(cache.get("static_cache", False)),
        }

    def forward_step(
        self,
        prev_token: torch.Tensor,
        aux_step: torch.Tensor,
        cache: dict[str, Any],
        *,
        step_idx: int | torch.Tensor,
        motif_cand_feats: torch.Tensor | None = None,
        motif_cand_targets: torch.Tensor | None = None,
        motif_cand_valid: torch.Tensor | None = None,
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        """Run one incremental DDCL step returning ``({"logits": (B, 256)}, cache)``."""
        tok_in = prev_token.unsqueeze(1) if prev_token.ndim == 1 else prev_token
        aux_in = aux_step.unsqueeze(1) if aux_step.ndim == 2 else aux_step
        tok_feat = self._embed_tokens(tok_in).to(aux_in.dtype)
        step_in = torch.cat([tok_feat, aux_in], dim=-1)
        cur_hidden = cache["lstm_hidden"]
        step_out, next_lstm_hidden = _run_lstm(self.step_lstm, step_in, cur_hidden)
        if cache.get("static_cache", False) and cur_hidden is not None:
            cur_hidden[0].copy_(next_lstm_hidden[0])
            cur_hidden[1].copy_(next_lstm_hidden[1])
            next_lstm_hidden = cur_hidden
        step_vec = self.step_drop(step_out[:, 0, :])

        paf = cache["precomputed_audio_feats"]
        parts = [step_vec]
        if self.cnn_encoder is not None:
            if paf is None or "cnn_feat" not in paf:
                raise ValueError("precomputed_audio_feats['cnn_feat'] required")
            parts.append(
                _select_step_slice(paf["cnn_feat"], step_idx, keep_time_dim=False).to(
                    step_vec.dtype
                )
            )
        elif self.past_branch is not None and self.future_branch is not None:
            if paf is None or "past_feat" not in paf or "future_feat" not in paf:
                raise ValueError(
                    "precomputed_audio_feats['past_feat'/'future_feat'] required"
                )
            parts.append(
                _select_step_slice(paf["past_feat"], step_idx, keep_time_dim=False).to(
                    step_vec.dtype
                )
            )
            parts.append(
                _select_step_slice(
                    paf["future_feat"], step_idx, keep_time_dim=False
                ).to(step_vec.dtype)
            )
        if self.future_rhythm_branch is not None:
            if paf is None or "rhythm_feat" not in paf:
                raise ValueError("precomputed_audio_feats['rhythm_feat'] required")
            parts.append(
                _select_step_slice(
                    paf["rhythm_feat"], step_idx, keep_time_dim=False
                ).to(step_vec.dtype)
            )
        if self.target_aux_proj is not None and self.target_aux_drop is not None:
            parts.append(
                self.target_aux_drop(
                    nn_func.gelu(self.target_aux_proj(aux_in[:, 0, :]))
                )
            )
        bi_ctx = cache["biaudio_ctx"]
        bi_step = (
            _select_step_slice(bi_ctx, step_idx, keep_time_dim=True)
            if bi_ctx is not None
            else None
        )
        if bi_step is not None and self.biaudio_drop is not None:
            parts.append(self.biaudio_drop(bi_step[:, 0, :].to(step_vec.dtype)))

        fused = torch.cat(parts, dim=-1)
        h = self.drop0(nn_func.leaky_relu(self.fc0(fused), negative_slope=0.3))
        h = self.drop1(nn_func.leaky_relu(self.fc1(h), negative_slope=0.3))

        copy_delta: torch.Tensor | None = None
        if self.motif_v3_head is not None and motif_cand_feats is not None:
            cf = (
                motif_cand_feats.unsqueeze(1)
                if motif_cand_feats.ndim == 3
                else motif_cand_feats
            )
            ct = (
                (
                    motif_cand_targets.unsqueeze(1)
                    if motif_cand_targets.ndim == 3
                    else motif_cand_targets
                )
                if motif_cand_targets is not None
                else None
            )
            cv = (
                (
                    motif_cand_valid.unsqueeze(1)
                    if motif_cand_valid.ndim == 2
                    else motif_cand_valid
                )
                if motif_cand_valid is not None
                else None
            )
            h_v3, copy_delta_v3 = self.motif_v3_head(h.unsqueeze(1), cf, ct, cv)
            h = h_v3[:, 0, :]
            copy_delta = copy_delta_v3[:, 0, :]

        next_mem_state = cache["mem_state"]
        if (
            self.causal_song_memory_head is not None
            and self.causal_song_memory_proj is not None
        ):
            cur_mem_h = self.drop1(
                nn_func.leaky_relu(
                    self.causal_song_memory_proj(self.step_drop(step_out)),
                    negative_slope=0.3,
                )
            )
            aud_for_mem = self._causal_memory_audio_rhythm(aux_in, bi_step)
            h_mem, mem_copy_delta, next_mem_state = self.causal_song_memory_head(
                cur_mem_h,
                aud_for_mem,
                tok_in,
                memory_state=next_mem_state,
                query_h=h.unsqueeze(1),
                step_idx=step_idx,
            )
            h = h_mem[:, 0, :]
            mem_bias = mem_copy_delta[:, 0, :]
            copy_delta = mem_bias if copy_delta is None else (copy_delta + mem_bias)

        logits = self.head(h).float()
        if copy_delta is not None:
            logits = logits + copy_delta
        next_cache = {
            **cache,
            "lstm_hidden": next_lstm_hidden,
            "mem_state": next_mem_state,
        }
        return {"logits": logits}, next_cache


class CosineResidualVectorQuantizer(nn.Module):
    """SoundStream-style cosine Residual Vector Quantizer (ITGPT §5.4.1).

    Applies ``num_quantizers`` residual stages with L2-normalized cosine lookup,
    straight-through estimator gradients, commitment + codebook loss, and
    dead-code replacement when a codebook entry's usage falls below threshold.

    Args:
        dim: Feature width per token (ITGPT: ``d_model // 2``).
        num_quantizers: Number of residual codebooks (ITGPT: ``4``).
        codebook_size: Entries per codebook (``256``).
        commitment_weight: Weight on commitment loss (``0.25``).
        dead_code_threshold: Minimum usage count before reviving a dead code.
    """

    def __init__(
        self,
        dim: int,
        *,
        num_quantizers: int = 4,
        codebook_size: int = 256,
        commitment_weight: float = 0.25,
        dead_code_threshold: float = 2.0,
    ) -> None:
        super().__init__()
        self.dim = int(dim)
        self.num_quantizers = int(num_quantizers)
        self.codebook_size = int(codebook_size)
        self.commitment_weight = float(commitment_weight)
        self.dead_code_threshold = float(dead_code_threshold)
        self.codebooks = nn.ParameterList(
            [
                nn.Parameter(
                    nn_func.normalize(torch.randn(self.codebook_size, self.dim), dim=-1)
                )
                for _ in range(self.num_quantizers)
            ]
        )

    def forward(self, inputs: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Quantize ``(N, S, dim)`` and return ``(quantized, vq_loss)``.

        Args:
            inputs: Continuous encoder tokens ``(N, S, dim)``.

        Returns:
            Tuple ``(quantized, vq_loss)`` where ``quantized`` matches
            ``inputs.shape`` and ``vq_loss`` is a scalar float32 tensor.
        """
        in_dtype = inputs.dtype
        residual = inputs.float()
        quantized_sum = torch.zeros_like(residual)
        total_loss = residual.new_zeros(())

        flat_shape = (-1, self.dim)
        for codebook in self.codebooks:
            flat_res = residual.reshape(flat_shape)
            res_norm = nn_func.normalize(flat_res, dim=-1, eps=1e-6)
            cb_norm = nn_func.normalize(codebook.float(), dim=-1, eps=1e-6)
            sim = torch.matmul(res_norm, cb_norm.t())
            indices = torch.argmax(sim, dim=-1)
            q_flat = nn_func.embedding(indices, cb_norm)
            q_stage = q_flat.reshape_as(residual)

            # Codebook + commitment loss in normalized cosine space.
            res_unit = res_norm.reshape_as(residual)
            cb_loss = nn_func.mse_loss(q_stage, res_unit.detach())
            commit_loss = nn_func.mse_loss(res_unit, q_stage.detach())
            total_loss = total_loss + cb_loss + self.commitment_weight * commit_loss

            # Straight-through residual update.
            q_st = res_unit + (q_stage - res_unit).detach()
            quantized_sum = quantized_sum + q_st
            residual = residual - q_stage.detach()

        return quantized_sum.to(in_dtype), total_loss


class _AttentionPool(nn.Module):
    """Single-query learned attention pooling over a sequence of tokens.

    Args:
        in_dim: Input token feature dimension.
        out_dim: Output pooled vector dimension.
    """

    def __init__(self, in_dim: int, out_dim: int) -> None:
        super().__init__()
        self.score = nn.Linear(in_dim, 1)
        self.proj = nn.Linear(in_dim, out_dim)
        _init_module(self.score)
        _init_module(self.proj)

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        """Pool ``(N, S, in_dim)`` into ``(N, out_dim)``.

        Args:
            tokens: Input token tensor of shape ``(N, S, in_dim)``.

        Returns:
            Attention-pooled tensor of shape ``(N, out_dim)``.
        """
        weights = torch.softmax(self.score(tokens).float(), dim=1).to(tokens.dtype)
        pooled = torch.sum(tokens * weights, dim=1)
        return self.proj(pooled)


class ItgptSelectionAudioEncoder(nn.Module):
    """ITGPT step-selection audio encoder (§5.4.1) with mel/RVQ, ITGPTs, and MERT modes.

    Args:
        audio_feature_type: ``"mel"`` or ``"mert"``.
        d_model: Main Transformer width (``256``).
        audio_radius: Frame radius around each step (``10`` -> 21 frames).
        cnn_hidden: Base conv channel count (``32`` -> ``4 * 32 = 128 = d_model // 2``).
        n_heads: Attention heads in the local audio Transformer layer.
        dropout: Dropout rate.
        audio_dropout: Extra dropout applied to MERT input features (``0.0``
            falls back to ``dropout``).
        use_rvq: Apply 4-codebook cosine RVQ.
        rvq_num_quantizers: Residual codebook count.
        rvq_codebook_size: Entries per codebook.
        rvq_commitment_weight: Commitment loss weight.
        use_small_audio_encoder: Use ``ITGPTs`` ``(13, 3)`` conv compression.
        use_mert_attack_sustain: Split MERT windows into pre/post onset halves
            with mean pooling before linear projection to ``d_model``.
    """

    def __init__(
        self,
        *,
        audio_feature_type: str,
        d_model: int = 256,
        audio_radius: int = constants.ITGPT_AUDIO_RADIUS,
        cnn_hidden: int = 32,
        n_heads: int = 8,
        dropout: float = 0.1,
        audio_dropout: float = 0.0,
        use_rvq: bool = True,
        rvq_num_quantizers: int = 4,
        rvq_codebook_size: int = 256,
        rvq_commitment_weight: float = 0.25,
        use_small_audio_encoder: bool = False,
        use_mert_attack_sustain: bool = False,
        mert_dim: int = constants.MERT_DIM,
    ) -> None:
        super().__init__()
        self.audio_feature_type = str(audio_feature_type)
        self.d_model = int(d_model)
        self.audio_radius = int(audio_radius)
        self.use_small_audio_encoder = bool(use_small_audio_encoder)
        self.use_mert_attack_sustain = bool(use_mert_attack_sustain)
        self.half_dim = self.d_model // 2
        eff_audio_drop = (
            float(audio_dropout) if float(audio_dropout) > 0.0 else float(dropout)
        )

        win_len = 2 * self.audio_radius + 1
        self.conv0: nn.Conv2d | None = None
        self.conv1: nn.Conv2d | None = None
        self.conv2: nn.Conv2d | None = None
        self.conv3: nn.Conv2d | None = None
        self.small_conv: nn.Conv2d | None = None
        self.rvq: CosineResidualVectorQuantizer | None = None
        self.pre_vq_norm: itgpt_tx.ItgptRmsNorm | None = None
        self.frame_pos: nn.Parameter | None = None
        self.freq_pos: nn.Parameter | None = None
        self.local_block: itgpt_tx.ItgptEncoderBlock | None = None
        self.attn_pool: _AttentionPool | None = None
        self.cnn_ff: nn.Sequential | None = None
        self.bypass_gate: nn.Sequential | None = None
        self.mert_norm: itgpt_tx.ItgptRmsNorm | None = None
        self.mert_in_drop: nn.Dropout | None = None
        self.mert_proj: nn.Linear | None = None
        self.mert_conv: nn.Conv1d | None = None
        self.mert_drop: nn.Dropout | None = None
        self.out_proj: nn.Linear

        if self.audio_feature_type == constants.AUDIO_TYPE_MEL:
            h = int(cnn_hidden)
            self.conv0 = nn.Conv2d(constants.MEL_N_CHANNELS, h, kernel_size=(7, 3))
            self.conv1 = nn.Conv2d(
                h, h, kernel_size=(3, 3), stride=(1, 3), padding=(1, 0)
            )
            self.conv2 = nn.Conv2d(h, h * 2, kernel_size=(3, 3))
            # Paper §5.4.1: final layer produces 2x channels = d_model / 2.
            self.conv3 = nn.Conv2d(
                h * 2, self.half_dim, kernel_size=(3, 3), stride=(1, 3), padding=(1, 0)
            )
            for layer in (self.conv0, self.conv1, self.conv2, self.conv3):
                _init_module(layer)

            # Spatial dims after 4 convs on (win_len, 80):
            # time: win_len - 8 (21 -> 13); freq: 80 -> 78 -> 26 -> 24 -> 8.
            self.n_t_out = max(1, win_len - 8)
            self.n_f_out = 8

            if self.use_small_audio_encoder:
                k_t = min(13, self.n_t_out)
                self.small_conv = nn.Conv2d(
                    self.half_dim, self.half_dim, kernel_size=(k_t, 3), padding=(0, 1)
                )
                _init_module(self.small_conv)
                self.out_proj = nn.Linear(self.half_dim, self.d_model)
                _init_module(self.out_proj)
            else:
                self.pre_vq_norm = itgpt_tx.ItgptRmsNorm(self.half_dim)
                if use_rvq:
                    self.rvq = CosineResidualVectorQuantizer(
                        self.half_dim,
                        num_quantizers=rvq_num_quantizers,
                        codebook_size=rvq_codebook_size,
                        commitment_weight=rvq_commitment_weight,
                    )
                self.frame_pos = nn.Parameter(
                    torch.zeros(1, self.n_t_out, 1, self.half_dim)
                )
                self.freq_pos = nn.Parameter(
                    torch.zeros(1, 1, self.n_f_out, self.half_dim)
                )
                nn.init.normal_(self.frame_pos, std=0.02)
                nn.init.normal_(self.freq_pos, std=0.02)
                local_heads = max(1, min(int(n_heads), self.half_dim // 16))
                while self.half_dim % local_heads != 0:
                    local_heads -= 1
                self.local_block = itgpt_tx.ItgptEncoderBlock(
                    self.half_dim, local_heads, dropout
                )
                self.attn_pool = _AttentionPool(self.half_dim, self.half_dim)
                # Reference sym_encoders.py: regularized CNN mean-pool bypass + gate.
                cnn_ff = nn.Sequential(
                    nn.Linear(self.half_dim, self.d_model),
                    nn.GELU(),
                    nn.Dropout(dropout),
                    nn.Linear(self.d_model, self.half_dim),
                    nn.Dropout(min(0.5, dropout + 0.05)),
                )
                bypass_gate = nn.Sequential(
                    nn.Linear(self.half_dim * 2, self.half_dim),
                    nn.GELU(),
                    nn.Linear(self.half_dim, self.half_dim),
                )
                self.cnn_ff = cnn_ff
                self.bypass_gate = bypass_gate
                for seq in (cnn_ff, bypass_gate):
                    for layer in seq:
                        _init_module(layer)
                self.out_proj = nn.Linear(self.half_dim, self.d_model)
                _init_module(self.out_proj)
        elif self.audio_feature_type == constants.AUDIO_TYPE_MERT:
            eff_mert_dim = int(mert_dim)
            self.mert_norm = itgpt_tx.ItgptRmsNorm(eff_mert_dim)
            self.mert_in_drop = nn.Dropout(eff_audio_drop)
            self.mert_drop = nn.Dropout(eff_audio_drop)
            self.out_proj = nn.Linear(self.d_model, self.d_model)
            if self.use_mert_attack_sustain:
                self.mert_proj = nn.Linear(eff_mert_dim * 2, self.d_model)
                for layer in (self.mert_proj, self.out_proj):
                    _init_module(layer)
            else:
                self.mert_proj = nn.Linear(eff_mert_dim, self.d_model)
                self.mert_conv = nn.Conv1d(
                    self.d_model, self.d_model, kernel_size=3, padding=1
                )
                self.attn_pool = _AttentionPool(self.d_model, self.d_model)
                for layer in (self.mert_proj, self.mert_conv, self.out_proj):
                    _init_module(layer)
        else:
            self.out_proj = nn.Linear(1, self.d_model)
            _init_module(self.out_proj)

    def forward(self, step_audio: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Encode per-step audio windows into ``(B, L, d_model)`` plus ``vq_loss``.

        Args:
            step_audio: ``(B, L, win, 80, 3)`` for log-mel or ``(B, L, win, 1024)``
                for MERT.

        Returns:
            Tuple ``(encoded, vq_loss)`` with ``encoded`` shaped ``(B, L, d_model)``.
        """
        b, seq_len = int(step_audio.shape[0]), int(step_audio.shape[1])
        zero_vq = step_audio.new_zeros((), dtype=torch.float32)

        if self.audio_feature_type == constants.AUDIO_TYPE_MERT:
            assert (
                self.mert_norm is not None
                and self.mert_in_drop is not None
                and self.mert_proj is not None
                and self.mert_drop is not None
            )
            flat = step_audio.reshape(b * seq_len, int(step_audio.shape[2]), -1)
            if self.use_mert_attack_sustain:
                win_len = int(flat.shape[1])
                if win_len == 2:
                    pre_mean = flat[:, 0, :]
                    post_mean = flat[:, 1, :]
                else:
                    mid = win_len // 2
                    pre_mean = flat[:, : mid + 1, :].mean(dim=1)
                    post_mean = flat[:, mid:, :].mean(dim=1)
                pooled = torch.cat(
                    [self.mert_norm(pre_mean), self.mert_norm(post_mean)], dim=-1
                )
                h = self.mert_drop(
                    nn_func.gelu(self.mert_proj(self.mert_in_drop(pooled)))
                )
                return self.out_proj(h).reshape(b, seq_len, self.d_model), zero_vq
            assert self.mert_conv is not None and self.attn_pool is not None
            h_in = self.mert_in_drop(self.mert_norm(flat))
            h = self.mert_drop(nn_func.gelu(self.mert_proj(h_in)))
            h = h + self.mert_drop(
                nn_func.gelu(self.mert_conv(h.transpose(1, 2)).transpose(1, 2))
            )
            pooled = self.out_proj(nn_func.gelu(self.attn_pool(h)))
            return pooled.reshape(b, seq_len, self.d_model), zero_vq

        assert (
            self.conv0 is not None
            and self.conv1 is not None
            and self.conv2 is not None
            and self.conv3 is not None
        )
        x = step_audio.reshape(
            b * seq_len,
            int(step_audio.shape[2]),
            int(step_audio.shape[3]),
            int(step_audio.shape[4]),
        )
        x = x.permute(0, 3, 1, 2).contiguous()  # (B*L, 3, win, 80)
        x = nn_func.gelu(self.conv0(x))
        x = nn_func.gelu(self.conv1(x))
        x = nn_func.gelu(self.conv2(x))
        x = nn_func.gelu(self.conv3(x))  # (B*L, half_dim, n_t_out, 8)

        if self.use_small_audio_encoder:
            assert self.small_conv is not None
            x = nn_func.gelu(self.small_conv(x))
            pooled = x.mean(dim=(2, 3))
            return self.out_proj(pooled).reshape(b, seq_len, self.d_model), zero_vq

        # Reshape to (B*L, 104, half_dim) for RMSNorm -> RVQ -> +2D pos -> Transformer.
        n_t, n_f = int(x.shape[2]), int(x.shape[3])
        assert (
            self.pre_vq_norm is not None
            and self.frame_pos is not None
            and self.freq_pos is not None
            and self.local_block is not None
            and self.attn_pool is not None
            and self.cnn_ff is not None
            and self.bypass_gate is not None
        )
        tokens = x.permute(0, 2, 3, 1).contiguous().reshape(b * seq_len, n_t * n_f, -1)
        tokens = self.pre_vq_norm(tokens)
        vq_loss = zero_vq
        if self.rvq is not None:
            tokens, vq_loss = self.rvq(tokens)
        pos_2d = (self.frame_pos[:, :n_t, :, :] + self.freq_pos[:, :, :n_f, :]).reshape(
            1, n_t * n_f, self.half_dim
        )
        tokens = self.local_block(tokens + pos_2d.to(tokens.dtype))
        trans_pooled = self.attn_pool(tokens)  # (B*L, half_dim)

        cnn_bypass = self.cnn_ff(x.mean(dim=(2, 3)))
        gate = torch.sigmoid(
            self.bypass_gate(torch.cat([trans_pooled, cnn_bypass], dim=-1))
        )
        fused = (1.0 - gate) * trans_pooled + gate * cnn_bypass
        return self.out_proj(fused).reshape(b, seq_len, self.d_model), vq_loss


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
            _init_module(layer)
        self.extra_proj: nn.Linear | None = (
            nn.Linear(self.aux_dim - 2, self.d_model) if self.aux_dim > 2 else None
        )
        if self.extra_proj is not None:
            _init_module(self.extra_proj)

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
            _init_module(layer)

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
            pos = torch.arange(pos_len, device=x.device)
            rel_pos = pos[None, :] - pos[:, None]
            buckets = self._relative_position_bucket(rel_pos)
            causal_mask: torch.Tensor | None = None
            if self.is_causal:
                causal_mask = torch.triu(
                    torch.ones((pos_len, pos_len), device=x.device, dtype=torch.bool),
                    diagonal=1,
                ).view(1, 1, pos_len, pos_len)
            if not torch.compiler.is_compiling():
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
        attn_out = _tpu_or_sdpa_attention(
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
        cap = max(1, int(max_cache_len))
        b = max(1, int(batch_size))
        return {
            "static": True,
            "k_buf": torch.zeros(
                (b, self.n_heads, cap, self.head_dim), device=device, dtype=dtype
            ),
            "v_buf": torch.zeros(
                (b, self.n_heads, cap, self.head_dim), device=device, dtype=dtype
            ),
            "step_of_slot": torch.full((cap,), -1, device=device, dtype=torch.long),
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
            attn_out = _tpu_or_sdpa_attention(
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
            attn_out = _tpu_or_sdpa_attention(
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


def _tpu_or_sdpa_attention(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    *,
    attn_mask: torch.Tensor | None,
    dropout_p: float,
    training: bool,
    is_causal: bool = False,
) -> torch.Tensor:
    """Compute scaled dot-product attention with a TPU-friendly matmul path.

    Args:
        q: Query tensor ``(B, H, S, D)``.
        k: Key tensor ``(B, H, T, D)``.
        v: Value tensor ``(B, H, T, D)``.
        attn_mask: Optional boolean keep-mask or additive float bias.
        dropout_p: Attention dropout probability when ``training`` is True.
        training: Whether the module is in training mode.
        is_causal: Use causal lower-triangular masking when ``attn_mask`` is None.

    Returns:
        Attention output tensor ``(B, H, S, D)``.
    """
    eff_drop = float(dropout_p) if training else 0.0
    if not runtime.is_tpu_device(q.device):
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
                attn_mask=attn_mask,
                dropout_p=eff_drop,
                is_causal=bool(is_causal and attn_mask is None),
                scale=1.0 / math.sqrt(float(head_dim)),
            )
            return out_pad[..., :head_dim]
        return nn_func.scaled_dot_product_attention(
            q,
            k,
            v,
            attn_mask=attn_mask,
            dropout_p=eff_drop,
            is_causal=bool(is_causal and attn_mask is None),
        )
    scale = 1.0 / math.sqrt(float(q.shape[-1]))
    scores = torch.matmul(q, k.transpose(-2, -1)) * scale
    if attn_mask is not None:
        if attn_mask.dtype == torch.bool:
            scores = scores.masked_fill(~attn_mask, -1e4)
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
            _init_module(layer)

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
                q_pos = torch.arange(q_len, device=queries.device)
                k_pos = torch.arange(kv_len, device=memory.device)
                rel_pos = k_pos[None, :] - q_pos[:, None]
                buckets = _t5_relative_position_bucket(
                    rel_pos,
                    num_buckets=self.num_buckets,
                    max_distance=self.max_distance,
                )
                if not torch.compiler.is_compiling():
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


class _BaseSeqSelectionModel(nn.Module):
    """Shared audio encoding and causal sequence forward base for ITGPT and GLA models."""

    has_audio: bool
    _slice_audio_aux: bool
    audio_aux_idx: torch.Tensor
    bag_table: torch.Tensor
    step_aux_enc: nn.Module
    step_emb: nn.Embedding
    bag_proj: nn.Module | None
    step_pos: nn.Parameter | None
    tok_ln: nn.Module
    tok_drop: nn.Module
    final_norm: nn.Module
    aux_head_skip: nn.Module | None
    heads: nn.ModuleList
    motif_v3_head: nn.Module | None
    causal_song_memory_head: nn.Module | None
    audio_encoder: nn.Module | None
    audio_drop: nn.Module | None
    kv_ln: nn.Module | None
    kv_drop: nn.Module | None
    audio_aux_enc: nn.Module
    audio_pos: nn.Parameter | None
    audio_layers: nn.ModuleList
    biaudio_encoder: nn.Module | None
    biaudio_proj: nn.Module | None
    biaudio_gate: nn.Parameter | None
    biaudio_drop: nn.Module | None
    aligned_audio_norm: nn.Module | None
    aligned_audio_proj: nn.Module | None
    aligned_audio_gate: nn.Parameter | None
    aligned_audio_drop: nn.Module | None

    def _slice_pos(self, pos: torch.Tensor, length: int) -> torch.Tensor:
        if length <= int(pos.shape[1]):
            return pos[:, :length, :]
        # Interpolate learned positional table if inference exceeds context_len.
        interp = nn_func.interpolate(
            pos.transpose(1, 2),
            size=length,
            mode="linear",
            align_corners=False,
        )
        return interp.transpose(1, 2)

    def _slice_audio_pos(
        self,
        pos: torch.Tensor,
        seq_len: int,
        valid_mask: torch.Tensor | None,
        *,
        dtype: torch.dtype,
    ) -> torch.Tensor:
        """Interpolate ``audio_pos`` per valid chart length for padded long batches."""
        if seq_len <= int(pos.shape[1]) or valid_mask is None:
            return self._slice_pos(pos, seq_len).to(dtype)
        lengths = valid_mask.to(torch.long).sum(dim=1).tolist()
        if all(int(n_b) == seq_len for n_b in lengths):
            return self._slice_pos(pos, seq_len).to(dtype)
        out = torch.zeros(
            (len(lengths), seq_len, int(pos.shape[2])),
            dtype=dtype,
            device=pos.device,
        )
        for b, n_b in enumerate(lengths):
            n_val = int(n_b)
            if n_val > 0:
                out[b, :n_val] = self._slice_pos(pos, n_val)[0].to(dtype)
        return out

    def _apply_tok_drop(
        self,
        toks: torch.Tensor,
        aux_tok: torch.Tensor,
        tok_drop_p: float,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        seq_len = int(toks.shape[1])
        if self.training and tok_drop_p > 0.0 and seq_len > 1:
            # Aligned token + aux dropout (preserve position 0).
            drop_mask = torch.rand(toks.shape, device=toks.device) < float(tok_drop_p)
            drop_mask[:, 0] = False
            drop_mask = drop_mask & (toks != constants.START_TOKEN_ID)
            toks = toks.masked_fill(drop_mask, constants.START_TOKEN_ID)
            aux_tok = aux_tok.masked_fill(drop_mask.unsqueeze(-1), 0.0)
        return toks, aux_tok

    def _project_aligned_audio(
        self,
        audio_ctx: torch.Tensor | None,
        seq_len: int,
        target_dtype: torch.dtype,
    ) -> torch.Tensor | None:
        if not (
            self.has_audio
            and audio_ctx is not None
            and self.aligned_audio_norm is not None
            and self.aligned_audio_proj is not None
            and self.aligned_audio_gate is not None
            and self.aligned_audio_drop is not None
        ):
            return None
        aligned_ctx = audio_ctx[:, :seq_len, :].to(target_dtype)
        return self.aligned_audio_drop(
            self.aligned_audio_gate.to(target_dtype)
            * self.aligned_audio_proj(self.aligned_audio_norm(aligned_ctx))
        )

    def _resolve_audio_context(
        self,
        step_audio: torch.Tensor | None,
        aux: torch.Tensor,
        *,
        audio_ctx: torch.Tensor | None,
        valid_mask: torch.Tensor | None,
        batch_size: int,
        rdrop_dedup_audio: bool,
    ) -> tuple[torch.Tensor | None, torch.Tensor]:
        vq_loss = aux.new_zeros((), dtype=torch.float32)
        if not (self.has_audio and audio_ctx is None):
            return audio_ctx, vq_loss
        assert step_audio is not None
        if rdrop_dedup_audio and batch_size > 1 and batch_size % 2 == 0:
            b_half = batch_size // 2
            aud_in = (
                step_audio[:b_half]
                if int(step_audio.shape[0]) == batch_size
                else step_audio
            )
            vm_half = valid_mask[:b_half] if valid_mask is not None else None
            ctx_half, vq_loss = self.encode_audio_context(
                aud_in, aux[:b_half], valid_mask=vm_half
            )
            return torch.cat([ctx_half, ctx_half], dim=0), vq_loss
        return self.encode_audio_context(step_audio, aux, valid_mask=valid_mask)

    def _compute_biaudio_fusion(
        self,
        aux: torch.Tensor,
        *,
        audio_ctx: torch.Tensor | None,
        biaudio_ctx: torch.Tensor | None,
        valid_mask: torch.Tensor | None,
        seq_len: int,
        target_dtype: torch.dtype,
        rdrop_dedup_audio: bool = False,
    ) -> tuple[torch.Tensor | None, torch.Tensor | None]:
        if not (
            self.biaudio_encoder is not None
            and self.biaudio_proj is not None
            and self.biaudio_gate is not None
            and self.biaudio_drop is not None
        ):
            return None, None
        batch_size = int(aux.shape[0])
        if biaudio_ctx is not None:
            b_ctx = biaudio_ctx
        elif rdrop_dedup_audio and batch_size > 1 and batch_size % 2 == 0:
            b_half = batch_size // 2
            a_half = audio_ctx[:b_half] if audio_ctx is not None else None
            vm_half = valid_mask[:b_half] if valid_mask is not None else None
            bi_half = self.encode_biaudio_context(
                aux[:b_half], audio_ctx=a_half, valid_mask=vm_half
            )
            b_ctx = torch.cat([bi_half, bi_half], dim=0)
        else:
            b_ctx = self.encode_biaudio_context(
                aux, audio_ctx=audio_ctx, valid_mask=valid_mask
            )
        aligned_bi = b_ctx[:, :seq_len, :].to(target_dtype)
        delta = self.biaudio_drop(
            self.biaudio_gate.to(target_dtype) * self.biaudio_proj(aligned_bi)
        )
        return delta, b_ctx

    def _build_mem_audio(
        self,
        aux: torch.Tensor,
        *,
        audio_ctx: torch.Tensor | None,
        b_ctx_mem: torch.Tensor | None,
        seq_len: int,
    ) -> torch.Tensor:
        aux_for_mem = (
            aux.index_select(-1, self.audio_aux_idx) if self._slice_audio_aux else aux
        )
        mem_parts = [aux_for_mem]
        if self.has_audio and audio_ctx is not None:
            mem_parts.append(audio_ctx[:, :seq_len, :].to(aux_for_mem.dtype))
        if b_ctx_mem is not None:
            mem_parts.append(b_ctx_mem[:, :seq_len, :].to(aux_for_mem.dtype))
        return torch.cat(mem_parts, dim=-1) if len(mem_parts) > 1 else mem_parts[0]

    def encode_audio_context(
        self,
        step_audio: torch.Tensor,
        aux: torch.Tensor,
        *,
        valid_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Encode full-window audio once for training or fast AR generation.

        Automatically strips causal hold-state columns from ``aux`` before
        conditioning the bidirectional audio layers.

        Args:
            step_audio: Per-step audio tensor ``(B, L, win, ...)``.
            aux: Per-step rhythm/side aux ``(B, L, aux_dim)``.
            valid_mask: Optional boolean mask ``(B, L)`` where ``True`` marks
                valid (non-padded) steps.

        Returns:
            Tuple ``(audio_ctx, vq_loss)`` with ``audio_ctx`` shaped
            ``(B, L, d_model)``.
        """
        assert (
            self.audio_encoder is not None
            and self.audio_drop is not None
            and self.kv_ln is not None
            and self.kv_drop is not None
        )
        seq_len = int(step_audio.shape[1])
        audio_feat, vq_loss = self.audio_encoder(
            _match_audio_dtype(step_audio, aux.dtype)
        )
        aux_for_audio = (
            aux.index_select(-1, self.audio_aux_idx) if self._slice_audio_aux else aux
        )
        audio_aux = self.audio_aux_enc(aux_for_audio)
        h = audio_feat
        if self.audio_pos is not None:
            h = h + self._slice_audio_pos(
                self.audio_pos, seq_len, valid_mask, dtype=audio_feat.dtype
            )
        h = self.kv_drop(self.kv_ln(self.audio_drop(h)))

        for block in self.audio_layers:
            h = block(h, audio_aux, valid_mask=valid_mask)
        return h, vq_loss

    def encode_biaudio_context(
        self,
        aux: torch.Tensor,
        *,
        audio_ctx: torch.Tensor | None = None,
        step_audio: torch.Tensor | None = None,
        valid_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Encode non-autoregressive audio+rhythm step context ``(B, L, d_model)``.

        Strictly slices ``audio_aux_idx`` (never arrow/hold/foot/motif labels).

        Args:
            aux: Per-step auxiliary tensor ``(B, L, aux_dim)``.
            audio_ctx: Optional pre-encoded step audio context ``(B, L, d_model)``.
            step_audio: Optional per-step audio windows ``(B, L, win, ...)``.
            valid_mask: Optional boolean validity mask ``(B, L)``.

        Returns:
            Bidirectional audio-rhythm context ``(B, L, d_model)``.
        """
        assert self.biaudio_encoder is not None
        if self.has_audio and audio_ctx is None and step_audio is not None:
            audio_ctx, _ = self.encode_audio_context(
                step_audio, aux, valid_mask=valid_mask
            )
        aux_for_audio = (
            aux.index_select(-1, self.audio_aux_idx) if self._slice_audio_aux else aux
        )
        return self.biaudio_encoder(
            aux_for_audio, extra_audio_feat=audio_ctx, valid_mask=valid_mask
        )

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
        """Run architecture-specific sequence stack and return ``(hidden, b_ctx_mem)``."""
        raise NotImplementedError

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
        """Run causal step decoder over ``(B, L)`` step sequence.

        Args:
            prev_tokens: Shifted previous arrow token IDs ``(B, L)``.
            aux: Per-step rhythm/side features ``(B, L, aux_dim)``.
            step_aux: Optional step-stream aux override (e.g. aligned token/aux
                dropout computed outside ``torch.compile``). Defaults to ``aux``.
            step_audio: Optional per-step audio windows ``(B, L, win, ...)``.
            audio_ctx: Optional pre-encoded audio context ``(B, L, d_model)``
                (used for fast autoregressive decoding without re-running CNN).
            biaudio_ctx: Optional pre-encoded bidirectional audio-rhythm context
                ``(B, L, d_model)``.
            valid_mask: Optional boolean mask ``(B, L)`` marking valid steps.
            audio_valid_mask: Optional boolean mask ``(B, T_aud)`` marking valid
                memory positions in pre-encoded ``audio_ctx`` when its length
                differs from ``valid_mask`` (defaults to ``valid_mask``).
            return_future: When True and ``prophetnet_horizons > 1``, include
                ``future_logits`` list for ProphetNet multi-horizon loss.
            tok_drop_p: Optional training-time aligned token & aux dropout rate.
            motif_cand_feats: Optional Motif v3 candidate tensor ``(B, L, K, 55)``.
            motif_cand_targets: Optional Motif v3 K4 target tensor ``(B, L, K, 4)``.
            motif_cand_valid: Optional Motif v3 candidate mask ``(B, L, K)``.
            rdrop_dedup_audio: Deduplicate mirrored R-Drop audio/BiAudio passes
                along the batch dimension when True.

        Returns:
            Dict with ``logits`` ``(B, L, 256)``, ``future_logits`` list, and
            scalar ``vq_loss``.
        """
        batch_size, seq_len = int(prev_tokens.shape[0]), int(prev_tokens.shape[1])
        audio_ctx, vq_loss = self._resolve_audio_context(
            step_audio,
            aux,
            audio_ctx=audio_ctx,
            valid_mask=valid_mask,
            batch_size=batch_size,
            rdrop_dedup_audio=rdrop_dedup_audio,
        )

        toks = prev_tokens.to(torch.long).clamp(0, constants.VOCAB_SIZE - 1)
        aux_tok = aux if step_aux is None else step_aux
        toks, aux_tok = self._apply_tok_drop(toks, aux_tok, tok_drop_p)

        step_aux_emb = self.step_aux_enc(aux_tok)
        tok_emb = self.step_emb(toks)
        if self.bag_proj is not None:
            bag_feat = nn_func.embedding(toks, self.bag_table).to(tok_emb.dtype)
            tok_emb = tok_emb + self.bag_proj(bag_feat)
        h = tok_emb
        if self.step_pos is not None:
            h = h + self._slice_pos(self.step_pos, seq_len).to(tok_emb.dtype)
        h = self.tok_drop(self.tok_ln(h))

        h, b_ctx_mem = self._run_seq_layers(
            h,
            seq_len=seq_len,
            step_aux_emb=step_aux_emb,
            aux=aux,
            audio_ctx=audio_ctx,
            biaudio_ctx=biaudio_ctx,
            valid_mask=valid_mask,
            audio_valid_mask=audio_valid_mask,
            rdrop_dedup_audio=rdrop_dedup_audio,
        )

        h = self.final_norm(h)
        if self.aux_head_skip is not None:
            h = h + self.aux_head_skip(aux_tok.to(h.dtype))

        future_logits = (
            [head(h).float() for head in self.heads[1:]]
            if return_future and len(self.heads) > 1
            else []
        )

        copy_delta: torch.Tensor | None = None
        if self.motif_v3_head is not None and motif_cand_feats is not None:
            h, copy_delta = self.motif_v3_head(
                h, motif_cand_feats, motif_cand_targets, motif_cand_valid
            )
        if self.causal_song_memory_head is not None:
            aud_for_mem = self._build_mem_audio(
                aux, audio_ctx=audio_ctx, b_ctx_mem=b_ctx_mem, seq_len=seq_len
            )
            h, mem_copy_delta, _ = self.causal_song_memory_head(
                h, aud_for_mem, toks, valid_mask=valid_mask
            )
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


class ItgptSelectionModel(_BaseSeqSelectionModel):
    """Paper-faithful ITGPT step selection Transformer (`omalley2026itgpt` §5.4).

    Faithfully mirrors ``ITGPTSymModel`` in ``miguelomalley/ITGPT/sym.py``:
      1. Step audio encoder (4-layer Conv2D + RMSNorm + 4-codebook cosine RVQ
         + 2D pos emb + local Transformer + attention pooling + CNN bypass
         gate; or ``ITGPTs`` conv downsampler; or MERT encoder).
      2. Discrete musical-rhythm ``_BucketedAuxEncoder`` for ``[Δprev, Δnext]``.
      3. Audio context path: 2 FiLM + T5 relative-bias self-attention blocks
         conditioned strictly on non-autoregressive aux columns.
      4. Causal step decoder: ``d_pre = d_model // 2`` token embedding +
         6 FiLM + T5-bias causal self-attention blocks -> ``proj_up`` to
         ``d_model`` -> optional StepCOVNet step-aligned audio residual ->
         2 interleaved (cross-attention + causal self-attention) blocks ->
         6 T5-bias causal self-attention blocks -> ProphetNet 4-horizon heads.

    Attributes:
        audio_aux_idx: Non-persistent buffer of non-autoregressive aux column
            indices passed to ``audio_aux_enc`` so bidirectional audio layers
            never observe causal hold states.
        bag_table: Non-persistent buffer holding the ``(258, 17)`` 4-panel
            bag-of-arrows lookup table.

    Args:
        aux_dim: Per-step rhythm/side scalar feature dimension.
        audio_feature_type: ``"mel"``, ``"mert"``, or ``"none"``.
        context_len: Maximum step sequence window length (paper: ``500``).
        audio_radius: Audio frame radius around each step (paper: ``10``).
        d_model: Main Transformer width (``256`` or ``512``).
        n_heads: Attention head count (paper: ``8``).
        n_audio_layers: Audio self-attention layer count (paper: ``2``).
        n_pre_cross_layers: Causal layers before cross-attention (paper: ``6``).
        n_cross_layers: Interleaved cross-attention layer count (paper: ``2``).
        n_post_cross_layers: Causal layers after cross-attention (paper: ``6``).
        cnn_hidden: Base CNN channel width (``32``).
        dropout: Transformer dropout rate (``0.1``).
        audio_dropout: Extra dropout for audio encoder and aligned fusion
            (``0.0`` falls back to ``dropout``).
        use_rvq: Enable 4-codebook cosine RVQ in log-mel encoder.
        rvq_num_quantizers: Residual codebook count.
        rvq_codebook_size: Entries per codebook (reference: ``512``).
        rvq_commitment_weight: Commitment loss weight.
        use_small_audio_encoder: Use ``ITGPTs`` small audio encoder.
        use_mert_attack_sustain: Use pre/post onset attack-sustain mean pool
            for MERT windows.
        use_abs_pos: Add learned ``step_pos`` and ``audio_pos`` embeddings.
        use_aligned_audio_fusion: Inject step-aligned ``audio_ctx[t]`` directly
            into ``h[t]`` via a learnable gate and enable T5 relative bias in
            cross-attention blocks.
        use_factored_step_input: Add 17-dim 4-panel bag-of-arrows projection
            onto step token embeddings and project ``step_aux`` into post-cross
            FiLM layers.
        use_aux_head_skip: Project causal ``step_aux`` through a direct
            residual MLP onto ``final_norm(h)`` before classification heads.
        aux_head_skip_dim: Hidden width of the ``aux_head_skip`` MLP.
        audio_aux_indices: Optional subset of ``aux`` column indices safe for
            the bidirectional audio encoder (excludes causal hold states).
        prophetnet_horizons: Multi-step training heads (paper: ``4``).
        mert_dim: Feature width for MERT audio embeddings.
        use_motif_v3_attention: Enable Motif v3 multi-candidate cross-attention.
        use_motif_v3_pointer_copy: Enable Motif v3 causal K4 pointer-copy gate.
        motif_v3_dim: Hidden width inside :class:`MotifV3CandidateHead`.
        motif_v3_cand_dim: Per-candidate input feature width for Motif v3.
        use_biaudio_encoder: Enable bidirectional Transformer over
            ``audio_aux_indices`` fused causally into decoder steps.
        biaudio_layers: Layer count for the bidirectional audio-rhythm encoder.
        use_causal_song_memory: Enable full-song causal memory attention +
            Klein-4 equivariant pointer-copy logit bias.
        causal_song_memory_dim: Hidden width inside
            :class:`FullSongCausalMemoryHead`.
        use_k4_equivariant_head: Replace dense ``Linear(d_model, 256)`` heads
            with orbit-shared :class:`K4EquivariantHead` (default ``False``).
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
        n_audio_layers: int = 2,
        n_pre_cross_layers: int = 6,
        n_cross_layers: int = 2,
        n_post_cross_layers: int = 6,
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
        use_aligned_audio_fusion: bool = False,
        use_factored_step_input: bool = False,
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
        self.aux_dim = int(aux_dim)
        self.audio_feature_type = str(audio_feature_type)
        self.context_len = int(context_len)
        self.d_model = int(d_model)
        self.d_pre = max(32, self.d_model // 2)
        self.pre_heads = max(1, int(n_heads) // 2)
        while self.d_pre % self.pre_heads != 0:
            self.pre_heads -= 1
        self.prophetnet_horizons = int(prophetnet_horizons)
        self.use_abs_pos = bool(use_abs_pos)
        self.use_aligned_audio_fusion = bool(use_aligned_audio_fusion)
        self.use_factored_step_input = bool(use_factored_step_input)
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

        self.step_emb = nn.Embedding(constants.VOCAB_SIZE, self.d_pre)
        self.bag_proj: nn.Linear | None = (
            nn.Linear(constants.BAG_OF_ARROWS_DIM, self.d_pre)
            if self.use_factored_step_input
            else None
        )
        if self.bag_proj is not None:
            _init_module(self.bag_proj)
        self.step_pos: nn.Parameter | None = (
            nn.Parameter(torch.zeros(1, self.context_len, self.d_pre))
            if self.use_abs_pos
            else None
        )
        if self.step_pos is not None:
            nn.init.normal_(self.step_pos, std=0.02)
        self.tok_ln = nn.LayerNorm(self.d_pre)
        self.tok_drop = nn.Dropout(float(dropout))
        self.step_aux_enc = _BucketedAuxEncoder(self.aux_dim, self.d_pre, dropout)
        self.post_aux_proj: nn.Linear | None = (
            nn.Linear(self.d_pre, self.d_model)
            if self.use_factored_step_input
            else None
        )
        if self.post_aux_proj is not None:
            _init_module(self.post_aux_proj)
        self.audio_aux_enc = _BucketedAuxEncoder(
            len(resolved_audio_aux), self.d_model, dropout
        )

        self.has_audio = self.audio_feature_type != constants.AUDIO_TYPE_NONE
        self.aligned_audio_norm: nn.LayerNorm | None = None
        self.aligned_audio_proj: nn.Linear | None = None
        self.aligned_audio_gate: nn.Parameter | None = None
        self.aligned_audio_drop: nn.Dropout | None = None
        if self.has_audio:
            self.audio_encoder: ItgptSelectionAudioEncoder | None = (
                ItgptSelectionAudioEncoder(
                    audio_feature_type=self.audio_feature_type,
                    d_model=self.d_model,
                    audio_radius=audio_radius,
                    cnn_hidden=cnn_hidden,
                    n_heads=n_heads,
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
                nn.Parameter(torch.zeros(1, self.context_len, self.d_model))
                if self.use_abs_pos
                else None
            )
            if self.audio_pos is not None:
                nn.init.normal_(self.audio_pos, std=0.02)
            self.audio_drop: nn.Dropout | None = nn.Dropout(eff_audio_drop)
            self.kv_ln: nn.LayerNorm | None = nn.LayerNorm(self.d_model)
            self.kv_drop: nn.Dropout | None = nn.Dropout(eff_audio_drop)
            self.audio_layers = nn.ModuleList(
                [
                    _FiLMTransformerBlock(
                        self.d_model,
                        n_heads,
                        dropout,
                        is_causal=False,
                        use_film=True,
                        max_len=max(2048, self.context_len),
                    )
                    for _ in range(int(n_audio_layers))
                ]
            )
            if self.use_aligned_audio_fusion:
                self.aligned_audio_norm = nn.LayerNorm(self.d_model)
                self.aligned_audio_proj = nn.Linear(self.d_model, self.d_model)
                self.aligned_audio_gate = nn.Parameter(torch.full((self.d_model,), 0.1))
                self.aligned_audio_drop = nn.Dropout(eff_audio_drop)
                _init_module(self.aligned_audio_proj)
            self.cross_layers = nn.ModuleList(
                [
                    _CrossAttentionBlock(
                        self.d_model,
                        n_heads,
                        dropout,
                        use_rel_pos_bias=self.use_aligned_audio_fusion,
                        max_len=max(2048, self.context_len),
                    )
                    for _ in range(int(n_cross_layers))
                ]
            )
            self.cross_interleaved_self = nn.ModuleList(
                [
                    _FiLMTransformerBlock(
                        self.d_model,
                        n_heads,
                        dropout,
                        is_causal=True,
                        use_film=self.use_factored_step_input,
                        max_len=max(2048, self.context_len),
                    )
                    for _ in range(int(n_cross_layers))
                ]
            )
        else:
            self.audio_encoder = None
            self.audio_pos = None
            self.audio_drop = None
            self.kv_ln = None
            self.kv_drop = None
            self.audio_layers = nn.ModuleList()
            self.cross_layers = nn.ModuleList()
            self.cross_interleaved_self = nn.ModuleList()

        self.pre_cross_layers = nn.ModuleList(
            [
                _FiLMTransformerBlock(
                    self.d_pre,
                    self.pre_heads,
                    dropout,
                    is_causal=True,
                    use_film=True,
                    max_len=max(2048, self.context_len),
                )
                for _ in range(int(n_pre_cross_layers))
            ]
        )
        self.proj_up = nn.Linear(self.d_pre, self.d_model)
        _init_module(self.proj_up)
        self.post_cross_layers = nn.ModuleList(
            [
                _FiLMTransformerBlock(
                    self.d_model,
                    n_heads,
                    dropout,
                    is_causal=True,
                    use_film=self.use_factored_step_input,
                    max_len=max(2048, self.context_len),
                )
                for _ in range(int(n_post_cross_layers))
            ]
        )
        self.final_norm = nn.LayerNorm(self.d_model)
        self.use_aux_head_skip = bool(use_aux_head_skip)
        self.aux_head_skip: nn.Sequential | None = None
        if self.use_aux_head_skip:
            skip_w = int(aux_head_skip_dim)
            skip = nn.Sequential(
                nn.Linear(self.aux_dim, skip_w),
                nn.GELU(),
                nn.Dropout(float(dropout)),
                nn.Linear(skip_w, self.d_model),
                nn.LayerNorm(self.d_model),
            )
            for layer in skip:
                _init_module(layer)
            self.aux_head_skip = skip
        self.use_k4_equivariant_head = bool(use_k4_equivariant_head)
        self.heads = nn.ModuleList(
            [
                _make_arrow_head(self.d_model, use_k4=self.use_k4_equivariant_head)
                for _ in range(self.prophetnet_horizons)
            ]
        )

        self.use_biaudio_encoder = bool(use_biaudio_encoder)
        self.biaudio_encoder: BidirectionalAudioRhythmEncoder | None = None
        self.biaudio_proj: nn.Linear | None = None
        self.biaudio_gate: nn.Parameter | None = None
        self.biaudio_drop: nn.Dropout | None = None
        if self.use_biaudio_encoder:
            self.biaudio_encoder = BidirectionalAudioRhythmEncoder(
                audio_aux_dim=len(resolved_audio_aux),
                d_model=self.d_model,
                n_heads=n_heads,
                n_layers=int(biaudio_layers),
                dropout=dropout,
                context_len=self.context_len,
                extra_feat_dim=self.d_model if self.has_audio else 0,
            )
            self.biaudio_proj = nn.Linear(self.d_model, self.d_model)
            self.biaudio_gate = nn.Parameter(torch.full((self.d_model,), 0.1))
            self.biaudio_drop = nn.Dropout(eff_audio_drop)
            _init_module(self.biaudio_proj)

        self.use_motif_v3_attention = bool(use_motif_v3_attention)
        self.use_motif_v3_pointer_copy = bool(use_motif_v3_pointer_copy)
        self.motif_v3_head: MotifV3CandidateHead | None = (
            MotifV3CandidateHead(
                hidden_dim=self.d_model,
                cand_dim=int(motif_v3_cand_dim),
                v3_dim=int(motif_v3_dim),
                n_heads=n_heads,
                dropout=dropout,
                use_attention=self.use_motif_v3_attention,
                use_pointer_copy=self.use_motif_v3_pointer_copy,
            )
            if (self.use_motif_v3_attention or self.use_motif_v3_pointer_copy)
            else None
        )
        self.use_causal_song_memory = bool(use_causal_song_memory)
        mem_aud_dim = (
            len(resolved_audio_aux)
            + (self.d_model if self.has_audio else 0)
            + (self.d_model if self.use_biaudio_encoder else 0)
        )
        self.causal_song_memory_head: FullSongCausalMemoryHead | None = (
            FullSongCausalMemoryHead(
                hidden_dim=self.d_model,
                audio_rhythm_dim=mem_aud_dim,
                mem_dim=int(causal_song_memory_dim),
                n_heads=n_heads,
                dropout=dropout,
            )
            if self.use_causal_song_memory
            else None
        )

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
        """Run ITGPT pre-cross, cross-attention, post-cross, and BiAudio blocks."""
        for block in self.pre_cross_layers:
            h = block(h, step_aux_emb, valid_mask=valid_mask)

        h = self.proj_up(h)
        post_aux_emb: torch.Tensor | None = (
            self.post_aux_proj(step_aux_emb) if self.post_aux_proj is not None else None
        )

        if self.has_audio and audio_ctx is not None:
            aligned_delta = self._project_aligned_audio(audio_ctx, seq_len, h.dtype)
            if aligned_delta is not None:
                h = h + aligned_delta
            mem_mask: torch.Tensor | None = None
            if audio_valid_mask is not None:
                mem_mask = audio_valid_mask[:, None, None, :].to(torch.bool)
            elif valid_mask is not None:
                mem_mask = valid_mask[:, None, None, :].to(torch.bool)
            for cross, self_blk in zip(
                self.cross_layers, self.cross_interleaved_self, strict=True
            ):
                h = cross(h, audio_ctx, memory_mask=mem_mask)
                h = self_blk(h, post_aux_emb, valid_mask=valid_mask)

        for block in self.post_cross_layers:
            h = block(h, post_aux_emb, valid_mask=valid_mask)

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
        batch_size: int,
        *,
        audio_ctx: torch.Tensor | None = None,
        audio_valid_mask: torch.Tensor | None = None,
        biaudio_ctx: torch.Tensor | None = None,
        max_cache_len: int | None = None,
        max_steps: int | None = None,
        static_cache: bool = False,
        device: torch.device | None = None,
        dtype: torch.dtype | None = None,
    ) -> dict[str, Any]:
        """Initialize incremental KV-cache and precomputed audio state."""
        eff_dev = (
            device
            if device is not None
            else (
                audio_ctx.device
                if audio_ctx is not None
                else (
                    biaudio_ctx.device
                    if biaudio_ctx is not None
                    else self.proj_up.weight.device
                )
            )
        )
        eff_dtype = (
            dtype
            if dtype is not None
            else (
                audio_ctx.dtype
                if audio_ctx is not None
                else (
                    biaudio_ctx.dtype
                    if biaudio_ctx is not None
                    else self.proj_up.weight.dtype
                )
            )
        )
        aligned_audio_delta: torch.Tensor | None = None
        cross_kv: list[tuple[torch.Tensor, torch.Tensor]] | None = None
        cross_rel_tables: list[torch.Tensor | None] = []
        cross_k_arange: torch.Tensor | None = None
        cross_max_q: int | None = None
        mem_mask: torch.Tensor | None = None
        audio_ctx_mem: torch.Tensor | None = None
        if self.has_audio and audio_ctx is not None:
            actx = audio_ctx.to(eff_dtype)
            if (
                self.aligned_audio_norm is not None
                and self.aligned_audio_proj is not None
                and self.aligned_audio_gate is not None
                and self.aligned_audio_drop is not None
            ):
                aligned_audio_delta = self.aligned_audio_drop(
                    self.aligned_audio_gate.to(eff_dtype)
                    * self.aligned_audio_proj(self.aligned_audio_norm(actx))
                )
            if self.cross_layers:
                cross_kv = [
                    cast(Any, cross).precompute_kv(actx) for cross in self.cross_layers
                ]
                kv_len = int(actx.shape[1])
                cross_max_q = max(
                    kv_len, int(max_steps) if max_steps is not None else kv_len
                )
                cross_k_arange = torch.arange(kv_len, device=eff_dev, dtype=torch.long)
                cross_rel_tables = [
                    cast(Any, cross).precompute_rel_bias_table(
                        cross_max_q, kv_len, device=eff_dev, dtype=eff_dtype
                    )
                    for cross in self.cross_layers
                ]
            if audio_valid_mask is not None:
                mem_mask = audio_valid_mask[:, None, None, :].to(torch.bool)
            if self.causal_song_memory_head is not None:
                audio_ctx_mem = actx

        biaudio_delta: torch.Tensor | None = None
        b_ctx_mem: torch.Tensor | None = None
        if (
            biaudio_ctx is not None
            and self.biaudio_proj is not None
            and self.biaudio_gate is not None
            and self.biaudio_drop is not None
        ):
            b_ctx_mem = biaudio_ctx.to(eff_dtype)
            biaudio_delta = self.biaudio_drop(
                self.biaudio_gate.to(eff_dtype) * self.biaudio_proj(b_ctx_mem)
            )

        b = max(1, int(batch_size))
        cap = (
            max(1, int(max_cache_len))
            if (max_cache_len is not None and int(max_cache_len) > 0)
            else max(1, int(max_steps) if max_steps is not None else 512)
        )
        if static_cache:
            pre_cross_kv: list[Any] = [
                cast(Any, blk).init_static_kv(b, cap, device=eff_dev, dtype=eff_dtype)
                for blk in self.pre_cross_layers
            ]
            cross_self_kv: list[Any] = [
                cast(Any, blk).init_static_kv(b, cap, device=eff_dev, dtype=eff_dtype)
                for blk in self.cross_interleaved_self
            ]
            post_cross_kv: list[Any] = [
                cast(Any, blk).init_static_kv(b, cap, device=eff_dev, dtype=eff_dtype)
                for blk in self.post_cross_layers
            ]
            m_cap = int(max_steps) if max_steps is not None else cap
            mem_state = (
                self.causal_song_memory_head.init_static_state(
                    b, m_cap, device=eff_dev, dtype=eff_dtype
                )
                if self.causal_song_memory_head is not None
                else None
            )
        else:
            pre_cross_kv = [None] * len(self.pre_cross_layers)
            cross_self_kv = [None] * len(self.cross_interleaved_self)
            post_cross_kv = [None] * len(self.post_cross_layers)
            mem_state = None

        return {
            "pre_cross_kv": pre_cross_kv,
            "cross_self_kv": cross_self_kv,
            "post_cross_kv": post_cross_kv,
            "cross_kv": cross_kv,
            "cross_rel_tables": cross_rel_tables,
            "cross_k_arange": cross_k_arange,
            "cross_max_q": cross_max_q,
            "mem_mask": mem_mask,
            "aligned_audio_delta": aligned_audio_delta,
            "audio_ctx_mem": audio_ctx_mem,
            "biaudio_delta": biaudio_delta,
            "b_ctx_mem": b_ctx_mem,
            "mem_state": mem_state,
            "max_cache_len": max_cache_len,
            "static_cache": bool(static_cache),
        }

    def slice_freerun_cache(
        self, cache: dict[str, Any], active_b: int
    ) -> dict[str, Any]:
        """Slice cached ITGPT KV/memory/audio tensors to active batch ``:active_b``."""
        n = int(active_b)

        def _slice_kv(kv: Any) -> Any:
            if kv is None:
                return None
            if isinstance(kv, dict):
                return {
                    **kv,
                    "k_buf": kv["k_buf"][:n],
                    "v_buf": kv["v_buf"][:n],
                }
            return (kv[0][:n], kv[1][:n])

        return {
            "pre_cross_kv": [_slice_kv(kv) for kv in cache["pre_cross_kv"]],
            "cross_self_kv": [_slice_kv(kv) for kv in cache["cross_self_kv"]],
            "post_cross_kv": [_slice_kv(kv) for kv in cache["post_cross_kv"]],
            "cross_kv": (
                [(k[:n], v[:n]) for k, v in cache["cross_kv"]]
                if cache["cross_kv"] is not None
                else None
            ),
            "cross_rel_tables": cache.get("cross_rel_tables", []),
            "cross_k_arange": cache.get("cross_k_arange"),
            "cross_max_q": cache.get("cross_max_q"),
            "mem_mask": (
                cache["mem_mask"][:n] if cache["mem_mask"] is not None else None
            ),
            "aligned_audio_delta": (
                cache["aligned_audio_delta"][:n]
                if cache["aligned_audio_delta"] is not None
                else None
            ),
            "audio_ctx_mem": (
                cache["audio_ctx_mem"][:n]
                if cache["audio_ctx_mem"] is not None
                else None
            ),
            "biaudio_delta": (
                cache["biaudio_delta"][:n]
                if cache["biaudio_delta"] is not None
                else None
            ),
            "b_ctx_mem": (
                cache["b_ctx_mem"][:n] if cache["b_ctx_mem"] is not None else None
            ),
            "mem_state": _slice_mem_state(cache.get("mem_state"), n),
            "max_cache_len": cache["max_cache_len"],
            "static_cache": bool(cache.get("static_cache", False)),
        }

    def forward_step(
        self,
        prev_token: torch.Tensor,
        aux_step: torch.Tensor,
        cache: dict[str, Any],
        *,
        step_idx: int | torch.Tensor,
        motif_cand_feats: torch.Tensor | None = None,
        motif_cand_targets: torch.Tensor | None = None,
        motif_cand_valid: torch.Tensor | None = None,
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        """Run single-step incremental decoding returning ``(out_dict, cache)``."""
        tok_in = prev_token.unsqueeze(1) if prev_token.ndim == 1 else prev_token
        aux_in = aux_step.unsqueeze(1) if aux_step.ndim == 2 else aux_step
        toks = tok_in.to(torch.long).clamp(0, constants.VOCAB_SIZE - 1)
        step_aux_emb = self.step_aux_enc(aux_in)
        tok_emb = self.step_emb(toks)
        if self.bag_proj is not None:
            bag_feat = nn_func.embedding(toks, self.bag_table).to(tok_emb.dtype)
            tok_emb = tok_emb + self.bag_proj(bag_feat)
        h = tok_emb
        if self.step_pos is not None:
            max_p = int(self.step_pos.shape[1]) - 1
            if isinstance(step_idx, torch.Tensor):
                pos_t = step_idx.clamp(0, max_p)
                h = h + _select_step_slice(self.step_pos, pos_t).to(tok_emb.dtype)
            else:
                pos_i = min(int(step_idx), max_p)
                h = h + self.step_pos[:, pos_i : pos_i + 1, :].to(tok_emb.dtype)
        h = self.tok_drop(self.tok_ln(h))

        max_cl = cache["max_cache_len"]
        pre_kv = list(cache["pre_cross_kv"])
        for i, block in enumerate(self.pre_cross_layers):
            h, pre_kv[i] = cast(Any, block).forward_step(
                h, step_aux_emb, pre_kv[i], pos_idx=step_idx, max_cache_len=max_cl
            )
        h = self.proj_up(h)
        post_aux_emb = (
            self.post_aux_proj(step_aux_emb) if self.post_aux_proj is not None else None
        )

        aligned_delta = cache["aligned_audio_delta"]
        if aligned_delta is not None:
            if isinstance(step_idx, torch.Tensor):
                h = h + _select_step_slice(aligned_delta, step_idx).to(h.dtype)
            elif int(step_idx) < int(aligned_delta.shape[1]):
                h = h + aligned_delta[:, int(step_idx) : int(step_idx) + 1, :].to(
                    h.dtype
                )

        cross_self_kv = list(cache["cross_self_kv"])
        cross_kv = cache["cross_kv"]
        if self.has_audio and cross_kv is not None:
            mem_mask = cache["mem_mask"]
            rel_tables = cache.get("cross_rel_tables") or [None] * len(
                self.cross_layers
            )
            k_arange = cache.get("cross_k_arange")
            max_q = cache.get("cross_max_q")
            for i, (cross, self_blk, c_kv, r_tbl) in enumerate(
                zip(
                    self.cross_layers,
                    self.cross_interleaved_self,
                    cross_kv,
                    rel_tables,
                    strict=True,
                )
            ):
                h = cast(Any, cross).forward_step(
                    h,
                    c_kv,
                    pos_idx=step_idx,
                    memory_mask=mem_mask,
                    rel_bias_table=r_tbl,
                    k_arange=k_arange,
                    max_q_len=max_q,
                )
                h, cross_self_kv[i] = cast(Any, self_blk).forward_step(
                    h,
                    post_aux_emb,
                    cross_self_kv[i],
                    pos_idx=step_idx,
                    max_cache_len=max_cl,
                )

        post_kv = list(cache["post_cross_kv"])
        for i, block in enumerate(self.post_cross_layers):
            h, post_kv[i] = cast(Any, block).forward_step(
                h, post_aux_emb, post_kv[i], pos_idx=step_idx, max_cache_len=max_cl
            )

        biaudio_delta = cache["biaudio_delta"]
        if biaudio_delta is not None:
            if isinstance(step_idx, torch.Tensor):
                h = h + _select_step_slice(biaudio_delta, step_idx).to(h.dtype)
            elif int(step_idx) < int(biaudio_delta.shape[1]):
                h = h + biaudio_delta[:, int(step_idx) : int(step_idx) + 1, :].to(
                    h.dtype
                )

        h = self.final_norm(h)
        if self.aux_head_skip is not None:
            h = h + self.aux_head_skip(aux_in.to(h.dtype))

        copy_delta: torch.Tensor | None = None
        if self.motif_v3_head is not None and motif_cand_feats is not None:
            cf = (
                motif_cand_feats.unsqueeze(1)
                if motif_cand_feats.ndim == 3
                else motif_cand_feats
            )
            ct = (
                (
                    motif_cand_targets.unsqueeze(1)
                    if motif_cand_targets.ndim == 3
                    else motif_cand_targets
                )
                if motif_cand_targets is not None
                else None
            )
            cv = (
                (
                    motif_cand_valid.unsqueeze(1)
                    if motif_cand_valid.ndim == 2
                    else motif_cand_valid
                )
                if motif_cand_valid is not None
                else None
            )
            h, copy_delta = self.motif_v3_head(h, cf, ct, cv)

        next_mem_state = cache["mem_state"]
        if self.causal_song_memory_head is not None:
            aux_for_mem = (
                aux_in.index_select(-1, self.audio_aux_idx)
                if self._slice_audio_aux
                else aux_in
            )
            mem_parts = [aux_for_mem]
            aud_mem = cache["audio_ctx_mem"]
            if self.has_audio and aud_mem is not None:
                mem_parts.append(
                    _select_step_slice(aud_mem, step_idx).to(aux_for_mem.dtype)
                )
            b_ctx_mem = cache["b_ctx_mem"]
            if b_ctx_mem is not None:
                mem_parts.append(
                    _select_step_slice(b_ctx_mem, step_idx).to(aux_for_mem.dtype)
                )
            aud_for_mem = (
                torch.cat(mem_parts, dim=-1) if len(mem_parts) > 1 else mem_parts[0]
            )
            h, mem_copy_delta, next_mem_state = self.causal_song_memory_head(
                h, aud_for_mem, toks, memory_state=next_mem_state, step_idx=step_idx
            )
            copy_delta = (
                mem_copy_delta if copy_delta is None else (copy_delta + mem_copy_delta)
            )

        logits = self.heads[0](h).float()
        if copy_delta is not None:
            logits = logits + copy_delta
        next_cache = {
            **cache,
            "pre_cross_kv": pre_kv,
            "cross_self_kv": cross_self_kv,
            "post_cross_kv": post_kv,
            "mem_state": next_mem_state,
        }
        return {"logits": logits}, next_cache


def build_selection_model(
    experiment: config.SelectionExperimentConfig,
) -> nn.Module:
    """Instantiate the configured DDC, DDCL, or ITGPT step selection model.

    Args:
        experiment: Full selection experiment configuration.

    Returns:
        Initialized PyTorch ``nn.Module``.

    Raises:
        ValueError: If ``model_type`` is unrecognized or Motif v3 flags lack
            ``dataset.use_motif_input=True``.
    """
    ds = experiment.dataset
    mc = experiment.model
    if (mc.use_motif_v3_attention or mc.use_motif_v3_pointer_copy) and not (
        ds.use_motif_input
    ):
        raise ValueError(
            "use_motif_v3_attention and use_motif_v3_pointer_copy require "
            "dataset.use_motif_input=True"
        )
    if mc.use_ddc_step_mert and ds.audio_feature_type != constants.AUDIO_TYPE_MERT:
        raise ValueError(
            "use_ddc_step_mert=True requires dataset.audio_feature_type == 'mert'"
        )
    v3_attn = bool(
        mc.use_motif_v3_attention or (ds.use_motif_input and ds.motif_version >= 3)
    )
    v3_ptr = bool(mc.use_motif_v3_pointer_copy and ds.use_motif_input)
    v3_cand_dim = config.effective_motif_v3_cand_dim(ds, mc)
    if mc.model_type == constants.MODEL_TYPE_DDC:
        return DdcSelectionModel(
            aux_dim=ds.aux_dim,
            lstm_units=mc.lstm_units,
            lstm_layers=mc.lstm_layers,
            dropout_rate=mc.dropout_rate,
            use_bag_of_arrows=mc.use_bag_of_arrows,
            use_aux_head_skip=mc.use_ddc_aux_head_skip,
            aux_head_skip_dim=mc.ddc_aux_head_skip_dim,
            use_motif_v3_attention=v3_attn,
            use_motif_v3_pointer_copy=v3_ptr,
            motif_v3_dim=mc.motif_v3_dim,
            motif_v3_cand_dim=v3_cand_dim,
            use_biaudio_encoder=mc.use_biaudio_encoder,
            biaudio_layers=mc.biaudio_layers,
            biaudio_dim=mc.biaudio_dim,
            audio_aux_indices=ds.audio_aux_indices,
            use_ddc_step_mert=mc.use_ddc_step_mert,
            mert_dim=mc.mert_dim,
            ddc_step_mert_dim=mc.ddc_step_mert_dim,
            ddc_step_mert_bottleneck_dim=mc.ddc_step_mert_bottleneck_dim,
            ddc_step_mert_dropout=mc.ddc_step_mert_dropout,
            use_causal_song_memory=mc.use_causal_song_memory,
            causal_song_memory_dim=mc.causal_song_memory_dim,
            mtp_horizons=mc.mtp_horizons,
            use_k4_equivariant_head=mc.use_k4_equivariant_head,
        )
    if mc.model_type in constants.DDCL_MODEL_TYPES:
        shared_ddcl_kw: dict[str, Any] = {
            "aux_dim": ds.aux_dim,
            "audio_feature_type": ds.audio_feature_type,
            "audio_radius": ds.audio_radius,
            "lstm_units": mc.lstm_units,
            "lstm_layers": mc.lstm_layers,
            "lstm_dropout": mc.lstm_dropout,
            "convlstm_filters": mc.convlstm_filters,
            "fc_dims": mc.fc_dims,
            "fc_dropout": mc.fc_dropout,
            "use_bag_of_arrows": mc.use_bag_of_arrows,
            "use_cnn_audio": mc.use_cnn_audio,
            "use_future_rhythm": mc.use_ddcl_future_rhythm,
            "use_target_aux_skip": mc.use_ddcl_target_aux_skip,
            "target_aux_skip_dim": mc.ddcl_target_aux_skip_dim,
            "mert_dim": mc.mert_dim,
            "mert_hidden_dim": mc.ddcl_mert_hidden_dim,
            "use_motif_v3_attention": v3_attn,
            "use_motif_v3_pointer_copy": v3_ptr,
            "motif_v3_dim": mc.motif_v3_dim,
            "motif_v3_cand_dim": v3_cand_dim,
            "use_biaudio_encoder": mc.use_biaudio_encoder,
            "biaudio_layers": mc.biaudio_layers,
            "audio_aux_indices": ds.audio_aux_indices,
            "mtp_horizons": mc.mtp_horizons,
            "use_causal_song_memory": mc.use_causal_song_memory,
            "causal_song_memory_dim": mc.causal_song_memory_dim,
        }
        if mc.model_type == constants.MODEL_TYPE_K4_DDCL:
            from stepcovnet.selection.k4_ddcl_model import (  # noqa: PLC0415
                K4StreamDdclSelectionModel,
            )

            return K4StreamDdclSelectionModel(
                **shared_ddcl_kw,
                hold_state_slice=ds.hold_state_slice,
                panel_recency_slice=ds.panel_recency_slice,
                motif_slice=ds.motif_slice,
                foot_stance_slice=ds.foot_stance_slice,
                ddcl_attn_layers=mc.ddcl_attn_layers,
                ddcl_attn_heads=mc.ddcl_attn_heads,
            )
        return DdclSelectionModel(
            **shared_ddcl_kw,
            use_k4_equivariant_head=mc.use_k4_equivariant_head,
        )
    if mc.model_type == constants.MODEL_TYPE_ITGPT:
        return ItgptSelectionModel(
            aux_dim=ds.aux_dim,
            audio_feature_type=ds.audio_feature_type,
            context_len=ds.context_len,
            audio_radius=ds.audio_radius,
            d_model=mc.d_model,
            n_heads=mc.n_heads,
            n_audio_layers=mc.n_audio_layers,
            n_pre_cross_layers=mc.n_pre_cross_layers,
            n_cross_layers=mc.n_cross_layers,
            n_post_cross_layers=mc.n_post_cross_layers,
            cnn_hidden=mc.cnn_hidden,
            dropout=mc.dropout_rate,
            audio_dropout=mc.audio_dropout,
            use_rvq=mc.use_rvq,
            rvq_num_quantizers=mc.rvq_num_quantizers,
            rvq_codebook_size=mc.rvq_codebook_size,
            rvq_commitment_weight=mc.rvq_commitment_weight,
            use_small_audio_encoder=mc.use_small_audio_encoder,
            use_mert_attack_sustain=mc.use_mert_attack_sustain,
            use_abs_pos=mc.use_abs_pos,
            use_aligned_audio_fusion=mc.use_aligned_audio_fusion,
            use_factored_step_input=mc.use_factored_step_input,
            use_aux_head_skip=mc.use_itgpt_aux_head_skip,
            aux_head_skip_dim=mc.itgpt_aux_head_skip_dim,
            audio_aux_indices=ds.audio_aux_indices,
            prophetnet_horizons=mc.prophetnet_horizons,
            mert_dim=mc.mert_dim,
            use_motif_v3_attention=v3_attn,
            use_motif_v3_pointer_copy=v3_ptr,
            motif_v3_dim=mc.motif_v3_dim,
            motif_v3_cand_dim=v3_cand_dim,
            use_biaudio_encoder=mc.use_biaudio_encoder,
            biaudio_layers=mc.biaudio_layers,
            use_causal_song_memory=mc.use_causal_song_memory,
            causal_song_memory_dim=mc.causal_song_memory_dim,
            use_k4_equivariant_head=mc.use_k4_equivariant_head,
        )
    if mc.model_type == constants.MODEL_TYPE_K4_ITGPT:
        from stepcovnet.selection.k4_itgpt_model import (  # noqa: PLC0415
            K4StreamItgptSelectionModel,
        )

        return K4StreamItgptSelectionModel(
            aux_dim=ds.aux_dim,
            audio_feature_type=ds.audio_feature_type,
            context_len=ds.context_len,
            audio_radius=ds.audio_radius,
            d_model=mc.d_model,
            n_heads=mc.n_heads,
            n_audio_layers=mc.n_audio_layers,
            n_pre_cross_layers=mc.n_pre_cross_layers,
            n_cross_layers=mc.n_cross_layers,
            n_post_cross_layers=mc.n_post_cross_layers,
            cnn_hidden=mc.cnn_hidden,
            dropout=mc.dropout_rate,
            audio_dropout=mc.audio_dropout,
            use_rvq=mc.use_rvq,
            rvq_num_quantizers=mc.rvq_num_quantizers,
            rvq_codebook_size=mc.rvq_codebook_size,
            rvq_commitment_weight=mc.rvq_commitment_weight,
            use_small_audio_encoder=mc.use_small_audio_encoder,
            use_mert_attack_sustain=mc.use_mert_attack_sustain,
            use_abs_pos=mc.use_abs_pos,
            use_aligned_audio_fusion=mc.use_aligned_audio_fusion,
            use_factored_step_input=mc.use_factored_step_input,
            use_aux_head_skip=mc.use_itgpt_aux_head_skip,
            aux_head_skip_dim=mc.itgpt_aux_head_skip_dim,
            audio_aux_indices=ds.audio_aux_indices,
            hold_state_slice=ds.hold_state_slice,
            panel_recency_slice=ds.panel_recency_slice,
            motif_slice=ds.motif_slice,
            foot_stance_slice=ds.foot_stance_slice,
            prophetnet_horizons=mc.prophetnet_horizons,
            mert_dim=mc.mert_dim,
            use_motif_v3_attention=v3_attn,
            use_motif_v3_pointer_copy=v3_ptr,
            motif_v3_dim=mc.motif_v3_dim,
            motif_v3_cand_dim=v3_cand_dim,
            use_biaudio_encoder=mc.use_biaudio_encoder,
            biaudio_layers=mc.biaudio_layers,
            use_causal_song_memory=mc.use_causal_song_memory,
            causal_song_memory_dim=mc.causal_song_memory_dim,
        )
    if mc.model_type in (constants.MODEL_TYPE_GLA, constants.MODEL_TYPE_K4_GLA):
        from stepcovnet.selection.gla_model import (  # noqa: PLC0415
            GlaHybridSelectionModel,
            K4StreamGlaSelectionModel,
        )

        shared_gla_kw: dict[str, Any] = {
            "aux_dim": ds.aux_dim,
            "audio_feature_type": ds.audio_feature_type,
            "context_len": ds.context_len,
            "audio_radius": ds.audio_radius,
            "d_model": mc.d_model,
            "n_heads": mc.n_heads,
            "n_layers": mc.n_layers,
            "n_audio_layers": mc.n_audio_layers,
            "window_size": mc.gla_local_window,
            "gla_chunk_size": mc.gla_chunk_size,
            "local_every": mc.gla_local_every,
            "cnn_hidden": mc.cnn_hidden,
            "dropout": mc.dropout_rate,
            "audio_dropout": mc.audio_dropout,
            "use_rvq": mc.use_rvq,
            "rvq_num_quantizers": mc.rvq_num_quantizers,
            "rvq_codebook_size": mc.rvq_codebook_size,
            "rvq_commitment_weight": mc.rvq_commitment_weight,
            "use_small_audio_encoder": mc.use_small_audio_encoder,
            "use_mert_attack_sustain": mc.use_mert_attack_sustain,
            "use_abs_pos": mc.use_abs_pos,
            "use_aligned_audio_fusion": mc.use_aligned_audio_fusion,
            "use_factored_step_input": mc.use_factored_step_input,
            "use_aux_head_skip": mc.use_itgpt_aux_head_skip,
            "aux_head_skip_dim": mc.itgpt_aux_head_skip_dim,
            "audio_aux_indices": ds.audio_aux_indices,
            "prophetnet_horizons": mc.prophetnet_horizons,
            "mert_dim": mc.mert_dim,
            "use_motif_v3_attention": v3_attn,
            "use_motif_v3_pointer_copy": v3_ptr,
            "motif_v3_dim": mc.motif_v3_dim,
            "motif_v3_cand_dim": v3_cand_dim,
            "use_biaudio_encoder": mc.use_biaudio_encoder,
            "biaudio_layers": mc.biaudio_layers,
            "use_causal_song_memory": mc.use_causal_song_memory,
            "causal_song_memory_dim": mc.causal_song_memory_dim,
        }
        if mc.model_type == constants.MODEL_TYPE_K4_GLA:
            return K4StreamGlaSelectionModel(
                **shared_gla_kw,
                hold_state_slice=ds.hold_state_slice,
                panel_recency_slice=ds.panel_recency_slice,
                motif_slice=ds.motif_slice,
                foot_stance_slice=ds.foot_stance_slice,
                k4_gla_cross_every=mc.k4_gla_cross_every,
            )
        return GlaHybridSelectionModel(
            **shared_gla_kw,
            use_k4_equivariant_head=mc.use_k4_equivariant_head,
        )
    raise ValueError(f"Unsupported selection model_type: {mc.model_type!r}")


def save_selection_checkpoint(
    model: nn.Module,
    experiment: config.SelectionExperimentConfig,
    path: str | pathlib.Path,
    *,
    extra: dict[str, Any] | None = None,
) -> None:
    """Save a selection model checkpoint with embedded experiment config.

    Args:
        model: Trained selection model.
        experiment: Experiment config for self-describing reload.
        path: Output ``.pt`` file path.
        extra: Optional metadata dict (epoch, val metrics, etc.).
    """
    out = pathlib.Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    raw_model = getattr(model, "_orig_mod", model)
    payload: dict[str, Any] = {
        "format": "stepcovnet_selection_v1",
        "experiment": experiment.as_dict(),
        "state_dict": runtime.to_cpu_state(raw_model.state_dict()),
    }
    if extra:
        payload["extra"] = dict(extra)
    torch.save(payload, out)


def is_selection_checkpoint(path: str | pathlib.Path) -> bool:
    """Check whether ``path`` holds a saved ``stepcovnet_selection_v1`` checkpoint.

    Args:
        path: Path to a ``.pt`` checkpoint file.

    Returns:
        True when the checkpoint payload uses ``stepcovnet_selection_v1``.
    """
    try:
        payload = torch.load(pathlib.Path(path), map_location="cpu", weights_only=False)
    except Exception:  # noqa: BLE001
        return False
    return (
        isinstance(payload, dict) and payload.get("format") == "stepcovnet_selection_v1"
    )


def load_selection_checkpoint(
    path: str | pathlib.Path,
    *,
    device: str | torch.device = "cpu",
) -> tuple[nn.Module, config.SelectionExperimentConfig, dict[str, Any]]:
    """Load a saved selection checkpoint and reconstruct its model.

    Args:
        path: Path to a ``.pt`` selection checkpoint.
        device: Target device for loaded weights.

    Returns:
        Tuple ``(model, experiment_config, extra)``.

    Raises:
        ValueError: If the checkpoint format is invalid.
    """
    payload = torch.load(pathlib.Path(path), map_location="cpu", weights_only=False)
    if (
        not isinstance(payload, dict)
        or payload.get("format") != "stepcovnet_selection_v1"
    ):
        raise ValueError(f"Not a valid stepcovnet selection checkpoint: {path}")
    experiment = config.SelectionExperimentConfig.from_dict(payload["experiment"])
    model = build_selection_model(experiment)
    model.load_state_dict(payload["state_dict"], strict=True)
    target_device = runtime.resolve_device(device)
    runtime.prepare_model_for_tpu(model, target_device)
    model.to(target_device)
    model.eval()
    return model, experiment, dict(payload.get("extra", {}))
