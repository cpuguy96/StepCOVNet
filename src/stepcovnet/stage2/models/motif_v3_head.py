"""Motif v3 multi-candidate cross-attention and K4 pointer-copy head."""

from __future__ import annotations

import math
from typing import Any

import torch
from torch import nn
from torch.nn import functional as nn_func

from stepcovnet import runtime
from stepcovnet.stage2 import constants
from stepcovnet.stage2.models import common


class _ChunkedBmmScatterAdd(torch.autograd.Function):
    """XLA/TPU-friendly dense ``scatter_add`` via chunked one-hot ``bmm``."""

    @staticmethod
    def forward(
        ctx: Any,
        flat_targets: torch.Tensor,
        probs: torch.Tensor,
        n_classes: int,
        chunk_rows: int,
        bmm_dtype: torch.dtype | None = None,
    ) -> torch.Tensor:
        """Scatter ``probs`` along last dim into ``n_classes`` buckets."""
        ctx.save_for_backward(flat_targets)
        orig_shape = probs.shape[:-1]
        k = int(probs.shape[-1])
        flat_t = flat_targets.reshape(-1, k)
        flat_p = probs.reshape(-1, k)
        eff_dtype = bmm_dtype if bmm_dtype is not None else flat_p.dtype
        n_rows = int(flat_p.shape[0])
        if n_rows <= chunk_rows:
            oh = nn_func.one_hot(flat_t, n_classes).to(eff_dtype)
            out = torch.bmm(flat_p.to(eff_dtype).unsqueeze(1), oh).squeeze(1)
        else:
            chunks: list[torch.Tensor] = []
            for start in range(0, n_rows, chunk_rows):
                end = min(n_rows, start + chunk_rows)
                oh = nn_func.one_hot(flat_t[start:end], n_classes).to(eff_dtype)
                chunks.append(
                    torch.bmm(flat_p[start:end].to(eff_dtype).unsqueeze(1), oh).squeeze(
                        1
                    )
                )
            out = torch.cat(chunks, dim=0)
        return out.to(flat_p.dtype).reshape(*orig_shape, n_classes)

    @staticmethod
    def backward(  # type: ignore[override]
        ctx: Any, grad_out: torch.Tensor
    ) -> tuple[None, torch.Tensor, None, None, None]:
        """Gather upstream class gradients back onto candidate slots."""
        (flat_targets,) = ctx.saved_tensors
        return (
            None,
            torch.gather(grad_out, dim=-1, index=flat_targets),
            None,
            None,
            None,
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
            common._init_module(layer)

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
                common._init_module(layer)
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
                common._init_module(layer)
            nn.init.zeros_(copy_gate_proj.weight)
            nn.init.constant_(copy_gate_proj.bias, -1.0)
            self.copy_gate_proj = copy_gate_proj

    def forward(
        self,
        h: torch.Tensor,
        cand_feats: torch.Tensor,
        cand_targets: torch.Tensor | None = None,
        cand_valid: torch.Tensor | None = None,
        *,
        k4_fold_table: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Attend over ``K`` candidates and optionally emit a K4 copy logit delta.

        Args:
            h: Decoder hidden states ``(B, L, hidden_dim)`` (or ``(B*4, L, hidden_dim)``
                when ``k4_fold_table`` is passed).
            cand_feats: Candidate features ``(B, L, K, cand_dim)``.
            cand_targets: Optional K4 arrow targets ``(B, L, K, 4)`` int64.
            cand_valid: Optional boolean validity mask ``(B, L, K)``.
            k4_fold_table: Optional ``(4, 256)`` Klein-4 involution table; when
                provided for 4-stream ``(B*4, L, ...)`` inputs, folds the 4
                streams into canonical ``(B, L, 256)`` before scattering.

        Returns:
            Tuple ``(h_enhanced, copy_logit_delta)`` with shapes
            ``(B, L, hidden_dim)`` and ``(B, L, 256)`` (or ``(B // 4, L, 256)``
            when ``k4_fold_table`` is provided) float32.
        """
        b, seq_len, k_cap, _ = cand_feats.shape
        valid = (
            cand_valid.to(torch.bool)
            if cand_valid is not None
            else (cand_feats[..., 0] > 0.5)
        )
        has_any = valid.any(dim=-1, keepdim=True)  # (B, L, 1)
        has_any_f = has_any.to(h.dtype)

        if k_cap > 0:
            slot0 = torch.arange(k_cap, device=h.device).view(1, 1, k_cap) == 0
            safe_valid = valid | ((~has_any) & slot0)
        else:
            safe_valid = valid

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
            # Elementwise dot + weighted sum avoids (1 x D_h) @ (D_h x K)
            # 128x128 TPU MXU padding waste and 5D transposes across K candidates.
            q = self.q_proj(h_normed).view(b, seq_len, 1, self.n_heads, self.head_dim)
            k = self.k_proj(c_emb).view(b, seq_len, k_cap, self.n_heads, self.head_dim)
            v = self.v_proj(c_emb).view(b, seq_len, k_cap, self.n_heads, self.head_dim)
            scores = (q * k).sum(dim=-1) * (1.0 / math.sqrt(float(self.head_dim)))
            scores = scores + self.cand_bias(c_emb)
            scores = scores.masked_fill(~safe_valid.unsqueeze(-1), -1e4)
            attn = torch.softmax(scores.float(), dim=-2).to(h.dtype)
            attn = attn * valid.unsqueeze(-1).to(h.dtype)
            ctx = (attn.unsqueeze(-1) * v).sum(dim=-3).reshape(b, seq_len, self.v3_dim)
            attn_out = self.attn_out_norm(self.attn_drop(self.out_proj(ctx)))
            gate = torch.sigmoid(self.attn_gate(h_normed)) * has_any_f
            h_out = h + gate * attn_out

        out_b = b // 4 if k4_fold_table is not None else b
        copy_delta = h.new_zeros(
            (out_b, seq_len, constants.N_ARROW_CLASSES), dtype=torch.float32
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
            copy_gate = (
                nn_func.softplus(self.copy_scale.float())
                * torch.sigmoid(self.copy_gate_proj(h_out).float())
                * has_any.float()
            )
            if k4_fold_table is not None:
                b_orig = b // 4
                weighted_probs = (0.25 * copy_gate * k4_probs).view(
                    b_orig, 4, seq_len, k_cap * 4
                )
                targets_4 = flat_targets.view(b_orig, 4, seq_len, k_cap * 4)
                stream_idx = torch.arange(
                    4, device=targets_4.device, dtype=torch.long
                ).view(1, 4, 1, 1)
                canon_targets = (
                    k4_fold_table[stream_idx, targets_4]
                    .transpose(1, 2)
                    .reshape(b_orig, seq_len, 4 * k_cap * 4)
                )
                canon_probs = weighted_probs.transpose(1, 2).reshape(
                    b_orig, seq_len, 4 * k_cap * 4
                )
                if runtime.is_tpu_device(h.device):
                    tpu_chunk = 8192 if h.dtype == torch.bfloat16 else 2048
                    copy_delta = _ChunkedBmmScatterAdd.apply(
                        canon_targets,
                        canon_probs,
                        constants.N_ARROW_CLASSES,
                        tpu_chunk,
                        h.dtype,
                    )
                else:
                    copy_delta = canon_probs.new_zeros(
                        (b_orig, seq_len, constants.N_ARROW_CLASSES)
                    ).scatter_add(-1, canon_targets, canon_probs)
            else:
                if runtime.is_tpu_device(h.device):
                    tpu_chunk = 8192 if h.dtype == torch.bfloat16 else 2048
                    copy_dist = _ChunkedBmmScatterAdd.apply(
                        flat_targets,
                        k4_probs,
                        constants.N_ARROW_CLASSES,
                        tpu_chunk,
                        h.dtype,
                    )
                else:
                    copy_dist = k4_probs.new_zeros(
                        (b, seq_len, constants.N_ARROW_CLASSES)
                    ).scatter_add(-1, flat_targets, k4_probs)
                copy_delta = copy_gate * copy_dist

        return h_out, copy_delta
