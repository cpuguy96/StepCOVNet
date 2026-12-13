"""Masked self-attention, hierarchical level attention, and AdaLN-Zero transformer blocks."""

from __future__ import annotations

from typing import cast

import torch
from torch import nn
from torch.nn import functional as nn_func

from stepcovnet.stage1.models.baselines import transformer
from stepcovnet.stage1.models.families import common


class MaskedMultiHeadSelfAttention(nn.Module):
    """Bidirectional multi-head self-attention with optional RoPE and mask."""

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        dropout: float,
        *,
        use_rope: bool = False,
        rope_base: float = 10000.0,
    ) -> None:
        super().__init__()
        self.d_model = int(d_model)
        self.n_heads = int(n_heads)
        self.head_dim = self.d_model // self.n_heads
        self.dropout = float(dropout)
        self.use_rope = bool(use_rope)
        if self.use_rope and self.head_dim % 2 != 0:
            raise ValueError(
                f"RoPE requires even head_dim, got {self.head_dim} "
                f"(d_model={d_model}, n_heads={n_heads})"
            )
        self.q_proj = nn.Linear(self.d_model, self.d_model)
        self.k_proj = nn.Linear(self.d_model, self.d_model)
        self.v_proj = nn.Linear(self.d_model, self.d_model)
        self.out_proj = nn.Linear(self.d_model, self.d_model)
        for proj in (self.q_proj, self.k_proj, self.v_proj, self.out_proj):
            common.init_linear_or_conv(proj)
        if self.use_rope:
            inv_freq = 1.0 / (
                float(rope_base)
                ** (
                    torch.arange(0, self.head_dim, 2, dtype=torch.float32)
                    / float(self.head_dim)
                )
            )
            self.register_buffer("inv_freq", inv_freq, persistent=False)
        else:
            self.register_buffer("inv_freq", None, persistent=False)

    def _apply_rope(self, x: torch.Tensor) -> torch.Tensor:
        """Apply 1D rotary positional embedding to ``(B, H, L, head_dim)``."""
        seq_len = int(x.shape[2])
        inv_freq = cast(torch.Tensor, self.inv_freq)
        pos = torch.arange(seq_len, device=x.device, dtype=torch.float32)
        angles = torch.outer(pos, inv_freq.float())
        cos = angles.cos().to(x.dtype).view(1, 1, seq_len, -1)
        sin = angles.sin().to(x.dtype).view(1, 1, seq_len, -1)
        x_even = x[..., 0::2]
        x_odd = x[..., 1::2]
        rot_even = x_even * cos - x_odd * sin
        rot_odd = x_even * sin + x_odd * cos
        return torch.stack((rot_even, rot_odd), dim=-1).flatten(-2)

    def forward(
        self,
        inputs: torch.Tensor,
        *,
        attn_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Apply bidirectional SDPA with optional RoPE and attention mask.

        Args:
            inputs: ``(B, L, d_model)``.
            attn_mask: Optional boolean SDPA mask ``(B, 1, L, L)``.

        Returns:
            Output tensor ``(B, L, d_model)``.
        """
        batch_size, seq_len, _ = inputs.shape
        q = (
            self.q_proj(inputs)
            .view(batch_size, seq_len, self.n_heads, self.head_dim)
            .transpose(1, 2)
        )
        k = (
            self.k_proj(inputs)
            .view(batch_size, seq_len, self.n_heads, self.head_dim)
            .transpose(1, 2)
        )
        v = (
            self.v_proj(inputs)
            .view(batch_size, seq_len, self.n_heads, self.head_dim)
            .transpose(1, 2)
        )
        if self.use_rope:
            q = self._apply_rope(q)
            k = self._apply_rope(k)
        dropout_p = self.dropout if self.training else 0.0
        attn_out = nn_func.scaled_dot_product_attention(
            q,
            k,
            v,
            attn_mask=attn_mask,
            dropout_p=dropout_p,
            is_causal=False,
        )
        merged = (
            attn_out.transpose(1, 2)
            .contiguous()
            .view(batch_size, seq_len, self.d_model)
        )
        return self.out_proj(merged)


class MaskedHierarchicalAttnBlock(nn.Module):
    """Mask-safe chunked intra-beat/inter-beat attention block for ITGPT-v2.

    Attributes:
        d_model: Feature width.
        frames_per_beat: Frames per beat (``24`` or ``6``).
        beats_per_chunk: Beats attending together per chunk.
    """

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        dropout: float,
        *,
        frames_per_beat: int,
        beats_per_chunk: int,
        max_chunks: int = 2048,
        cond_dim: int = 0,
        use_chunk_pos_emb: bool = True,
    ) -> None:
        super().__init__()
        self.d_model = int(d_model)
        self.frames_per_beat = int(frames_per_beat)
        self.beats_per_chunk = int(beats_per_chunk)
        self.cond_dim = int(cond_dim)
        self.use_chunk_pos_emb = bool(use_chunk_pos_emb)
        total_frames = self.beats_per_chunk * self.frames_per_beat
        self.pos_emb = nn.Parameter(
            torch.empty(1, total_frames, self.d_model, dtype=torch.float32)
        )
        nn.init.normal_(self.pos_emb, mean=0.0, std=0.02)
        self.chunk_pos_emb: nn.Embedding | None = None
        if self.use_chunk_pos_emb:
            self.chunk_pos_emb = nn.Embedding(max_chunks, self.d_model)
            nn.init.trunc_normal_(
                self.chunk_pos_emb.weight, mean=0.0, std=0.02, a=-0.04, b=0.04
            )
        self.norm1 = transformer.ItgptRmsNorm(self.d_model)
        self.attn = MaskedMultiHeadSelfAttention(self.d_model, n_heads, dropout)
        self.attn_norm = transformer.ItgptRmsNorm(self.d_model)
        self.ffn = transformer.ItgptFFN(self.d_model, dropout)
        self.norm2 = transformer.ItgptRmsNorm(self.d_model)
        self.ada_proj: nn.Linear | None = None
        if self.cond_dim > 0:
            self.ada_proj = nn.Linear(self.cond_dim, 6 * self.d_model)
            nn.init.zeros_(self.ada_proj.weight)
            nn.init.zeros_(self.ada_proj.bias)
            # Non-zero initial residual gates ensure step-1 gradients to all params.
            with torch.no_grad():
                self.ada_proj.bias[2 * self.d_model : 3 * self.d_model].fill_(1.0)
                self.ada_proj.bias[5 * self.d_model : 6 * self.d_model].fill_(1.0)

    def forward(
        self,
        h_beat: torch.Tensor,
        *,
        batch_size: int,
        n_beats: int,
        beat_mask: torch.Tensor,
        cond: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Apply chunked attention with zero padding leakage across beats.

        Args:
            h_beat: ``(B * T, frames_per_beat, d_model)``.
            batch_size: Batch size ``B``.
            n_beats: Padded beat count ``T`` (multiple of ``beats_per_chunk``).
            beat_mask: Boolean valid-beat mask ``(B, T)``.
            cond: Optional conditioning vector ``(B, cond_dim)`` for AdaLN-Zero.

        Returns:
            Masked tensor ``(B * T, frames_per_beat, d_model)``.
        """
        chunk = self.beats_per_chunk
        frames = self.frames_per_beat
        num_chunks = n_beats // chunk
        n_chunk_rows = batch_size * num_chunks
        n_beat_rows = batch_size * n_beats

        m_beat = beat_mask.to(dtype=h_beat.dtype).view(n_beat_rows, 1, 1)
        hidden = self.norm1(h_beat) * m_beat
        hidden = hidden.reshape(
            batch_size, num_chunks, chunk * frames, self.d_model
        ).reshape(n_chunk_rows, chunk * frames, self.d_model)

        chunk_valid = (
            beat_mask.to(dtype=torch.bool)
            .view(batch_size, num_chunks, chunk, 1)
            .expand(batch_size, num_chunks, chunk, frames)
            .reshape(n_chunk_rows, chunk * frames)
        )
        cv_f = chunk_valid.to(dtype=hidden.dtype).unsqueeze(-1)
        hidden = (hidden + self.pos_emb.to(hidden.dtype)) * cv_f

        if self.chunk_pos_emb is not None:
            chunk_idx = torch.arange(num_chunks, dtype=torch.long, device=hidden.device)
            chunk_emb = self.chunk_pos_emb(chunk_idx).to(hidden.dtype)
            chunk_emb = (
                chunk_emb.unsqueeze(0)
                .expand(batch_size, num_chunks, self.d_model)
                .reshape(n_chunk_rows, 1, self.d_model)
            )
            hidden = (hidden + chunk_emb) * cv_f

        attn_mask = common.build_sdpa_mask(chunk_valid) if chunk > 1 else None

        if self.ada_proj is not None and cond is not None:
            mods = (
                self.ada_proj(cond.to(hidden.dtype))
                .view(batch_size, 1, 1, 6 * self.d_model)
                .expand(batch_size, num_chunks, 1, 6 * self.d_model)
                .reshape(n_chunk_rows, 1, 6 * self.d_model)
            )
            s1, b1, g1, s2, b2, g2 = mods.chunk(6, dim=-1)
            h_attn_in = (hidden * (1.0 + s1) + b1) * cv_f
            attended = hidden + g1 * (self.attn(h_attn_in, attn_mask=attn_mask) * cv_f)
            h_ffn_in = (self.attn_norm(attended) * (1.0 + s2) + b2) * cv_f
            out = attended + g2 * (self.ffn(h_ffn_in) * cv_f)
        else:
            attended = hidden + self.attn(hidden, attn_mask=attn_mask) * cv_f
            out = attended + self.ffn(self.attn_norm(attended) * cv_f) * cv_f

        out = (
            out.reshape(batch_size, num_chunks, chunk, frames, self.d_model).reshape(
                n_beat_rows, frames, self.d_model
            )
            * m_beat
        )
        return self.norm2(out) * m_beat


class AdaLNZeroTransformerBlock(nn.Module):
    """Pre-norm Transformer encoder block with AdaLN-Zero, DropPath, and mask."""

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        cond_dim: int,
        dropout: float,
        drop_path: float = 0.0,
        *,
        use_rope: bool = True,
    ) -> None:
        super().__init__()
        self.d_model = int(d_model)
        self.norm1 = transformer.ItgptRmsNorm(self.d_model)
        self.attn = MaskedMultiHeadSelfAttention(
            self.d_model, n_heads, dropout, use_rope=use_rope
        )
        self.norm2 = transformer.ItgptRmsNorm(self.d_model)
        self.ffn = transformer.ItgptFFN(self.d_model, dropout)
        self.drop_path = common.DropPath(drop_path)
        self.ada_proj = nn.Linear(int(cond_dim), 6 * self.d_model)
        nn.init.zeros_(self.ada_proj.weight)
        nn.init.zeros_(self.ada_proj.bias)
        with torch.no_grad():
            self.ada_proj.bias[2 * self.d_model : 3 * self.d_model].fill_(1.0)
            self.ada_proj.bias[5 * self.d_model : 6 * self.d_model].fill_(1.0)

    def forward(
        self,
        x: torch.Tensor,
        cond: torch.Tensor,
        *,
        valid_mask: torch.Tensor,
        attn_mask: torch.Tensor,
    ) -> torch.Tensor:
        """Apply masked AdaLN-Zero attention + FFN with DropPath.

        Args:
            x: Input sequence ``(B, L, d_model)``.
            cond: Bottlenecked condition ``(B, cond_dim)``.
            valid_mask: Boolean valid-token mask ``(B, L)``.
            attn_mask: Boolean SDPA mask ``(B, 1, L, L)``.

        Returns:
            Updated masked sequence ``(B, L, d_model)``.
        """
        vm_f = valid_mask.to(dtype=x.dtype).unsqueeze(-1)
        s1, b1, g1, s2, b2, g2 = (
            self.ada_proj(cond.to(x.dtype)).unsqueeze(1).chunk(6, dim=-1)
        )
        h1 = (self.norm1(x) * (1.0 + s1) + b1) * vm_f
        x = (
            x + self.drop_path(g1 * (self.attn(h1, attn_mask=attn_mask) * vm_f))
        ) * vm_f
        h2 = (self.norm2(x) * (1.0 + s2) + b2) * vm_f
        return (x + self.drop_path(g2 * (self.ffn(h2) * vm_f))) * vm_f


__all__ = [
    "MaskedMultiHeadSelfAttention",
    "MaskedHierarchicalAttnBlock",
    "AdaLNZeroTransformerBlock",
]
