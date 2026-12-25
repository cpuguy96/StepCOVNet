"""Hierarchical Transformer building blocks for ITGPT placement (`omalley2026itgpt`).

Uses :func:`torch.nn.functional.scaled_dot_product_attention` (FlashAttention /
cuDNN SDPA on CUDA) and Xavier uniform weight initialization.
"""

from __future__ import annotations

import torch
from torch import nn

from stepcovnet.nn import transformer as nn_tx
from stepcovnet.slot48 import placement_common as pc

_init_linear_or_conv = pc.init_xavier_uniform
ItgptRmsNorm = nn_tx.ItgptRmsNorm
ItgptFFN = nn_tx.ItgptFFN
ItgptMultiHeadSelfAttention = nn_tx.ItgptMultiHeadSelfAttention
ItgptEncoderBlock = nn_tx.ItgptEncoderBlock
ItgptNormlessEncoderBlock = nn_tx.ItgptNormlessEncoderBlock


class ItgptGatedCompression(nn.Module):
    """ITGPT ``GatedCompression`` (value * sigmoid(gate) + RMSNorm).

    Args:
        in_features: Incoming feature width.
        out_features: Compressed output width.
    """

    def __init__(self, in_features: int, out_features: int) -> None:
        super().__init__()
        self.in_features = int(in_features)
        self.out_features = int(out_features)
        self.proj = nn.Linear(self.in_features, self.out_features * 2)
        self.norm = ItgptRmsNorm(self.out_features)
        _init_linear_or_conv(self.proj)

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        """Compress the last axis.

        Args:
            inputs: ``(..., in_features)``.

        Returns:
            ``(..., out_features)``.
        """
        value, gate = self.proj(inputs).chunk(2, dim=-1)
        return self.norm(value * torch.sigmoid(gate))


class ItgptHierarchicalAttnBlock(nn.Module):
    """ITGPT ``HierarchicalAttnBlock`` over ``beats_per_chunk`` groups.

    Args:
        d_model: Model width.
        n_heads: Attention heads.
        dropout: Dropout rate.
        frames_per_beat: Frames kept per beat (24 or 6).
        beats_per_chunk: Beats attending together in one chunk.
        max_chunks: Chunk positional embedding table size.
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
    ) -> None:
        super().__init__()
        self.d_model = int(d_model)
        self.frames_per_beat = int(frames_per_beat)
        self.beats_per_chunk = int(beats_per_chunk)
        total_frames = self.beats_per_chunk * self.frames_per_beat
        self.pos_emb = nn.Parameter(
            torch.empty(1, total_frames, self.d_model, dtype=torch.float32)
        )
        nn.init.normal_(self.pos_emb, mean=0.0, std=0.02)
        self.chunk_pos_emb = nn.Embedding(max_chunks, self.d_model)
        nn.init.trunc_normal_(
            self.chunk_pos_emb.weight, mean=0.0, std=0.02, a=-0.04, b=0.04
        )
        self.attn_block = ItgptNormlessEncoderBlock(self.d_model, n_heads, dropout)
        self.norm1 = ItgptRmsNorm(self.d_model)
        self.norm2 = ItgptRmsNorm(self.d_model)

    def forward(
        self,
        h_beat: torch.Tensor,
        *,
        batch_size: int,
        n_beats: int,
    ) -> torch.Tensor:
        """Chunk frames and apply intra-chunk attention.

        Args:
            h_beat: ``(B * T, frames_per_beat, d_model)``.
            batch_size: Batch size ``B``.
            n_beats: Padded beat count ``T`` (multiple of ``beats_per_chunk``).

        Returns:
            Tensor with shape ``(B * T, frames_per_beat, d_model)``.
        """
        hidden = self.norm1(h_beat)
        chunk = self.beats_per_chunk
        frames = self.frames_per_beat
        num_chunks = n_beats // chunk
        n_chunk_rows = batch_size * num_chunks
        n_beat_rows = batch_size * n_beats
        hidden = hidden.reshape(
            batch_size, num_chunks, chunk * frames, self.d_model
        ).reshape(n_chunk_rows, chunk * frames, self.d_model)
        hidden = hidden + self.pos_emb.to(hidden.dtype)
        chunk_idx = torch.arange(num_chunks, dtype=torch.long, device=hidden.device)
        chunk_emb = self.chunk_pos_emb(chunk_idx).to(hidden.dtype)
        chunk_emb = (
            chunk_emb.unsqueeze(0)
            .expand(batch_size, num_chunks, self.d_model)
            .reshape(n_chunk_rows, 1, self.d_model)
        )
        hidden = hidden + chunk_emb
        hidden = self.attn_block(hidden)
        hidden = hidden.reshape(
            batch_size, num_chunks, chunk, frames, self.d_model
        ).reshape(n_beat_rows, frames, self.d_model)
        return self.norm2(hidden)
