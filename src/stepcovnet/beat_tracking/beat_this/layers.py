# Adapted from Beat This! (https://github.com/CPJKU/beat_this)
# Original work: Copyright (c) 2024 Institute of Computational Perception, JKU Linz, Austria
# Licensed under the MIT License (full text in THIRD_PARTY_LICENSES.md).
# Modifications: Copyright 2026 Chimezie Iwuanyanwu (cpuguy96), Apache-2.0.
"""Neural transformer and convolutional-stem building blocks for Beat This!."""

from __future__ import annotations

import contextlib
from typing import Any

import torch
from torch import nn
from torch.nn import functional as nn_func


def rotate_half(x: torch.Tensor) -> torch.Tensor:
    """Rotate adjacent even/odd feature pairs ``(x0, x1) -> (-x1, x0)``."""
    x_pairs = x.unflatten(-1, (-1, 2))
    x1, x2 = x_pairs.unbind(dim=-1)
    return torch.stack((-x2, x1), dim=-1).flatten(-2)


class RotaryEmbedding(nn.Module):
    """Minimal rotary positional embedding matching ``rotary-embedding-torch``."""

    def __init__(self, dim: int, theta: float = 10000.0) -> None:
        super().__init__()
        inv_freq = 1.0 / (
            float(theta) ** (torch.arange(0, dim, 2, dtype=torch.float32) / float(dim))
        )
        self.freqs = nn.Parameter(inv_freq, requires_grad=False)

    def rotate_queries_or_keys(self, t: torch.Tensor) -> torch.Tensor:
        """Apply rotary position embeddings along sequence dimension ``-2``."""
        seq_len = t.shape[-2]
        positions = torch.arange(seq_len, device=t.device, dtype=self.freqs.dtype)
        angles = torch.outer(positions, self.freqs).repeat_interleave(2, dim=-1)
        cos = angles.cos()
        sin = angles.sin()
        t_fp32 = t.float()
        rotated = (t_fp32 * cos) + (rotate_half(t_fp32) * sin)
        return rotated.to(t.dtype)


class Permute(nn.Module):
    """Permute tensor dimensions inside an :class:`nn.Sequential` container."""

    def __init__(self, *dims: int) -> None:
        super().__init__()
        self.dims = dims

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Return ``x.permute(*self.dims)``."""
        return x.permute(*self.dims)


class Unsqueeze(nn.Module):
    """Insert a singleton dimension inside an :class:`nn.Sequential` container."""

    def __init__(self, dim: int) -> None:
        super().__init__()
        self.dim = int(dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Return ``x.unsqueeze(self.dim)``."""
        return x.unsqueeze(self.dim)


class ConcatFreqChannels(nn.Module):
    """Reshape ``(batch, channels, freqs, time)`` to ``(batch, time, channels * freqs)``."""

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Flatten channels and frequency bins per time step."""
        batch, channels, freqs, time = x.shape
        return x.permute(0, 3, 1, 2).reshape(batch, time, channels * freqs)


class RMSNorm(nn.Module):
    """L2-normalized RMSNorm matching Beat This! / BS-RoFormer weights."""

    def __init__(self, size: int, dim: int = -1) -> None:
        super().__init__()
        if dim >= 0:
            raise ValueError(f"dim must be negative, got {dim}")
        self.scale = float(size) ** 0.5
        self.gamma = nn.Parameter(torch.ones((size,) + (1,) * (abs(dim) - 1)))
        self.dim = int(dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Normalize ``x`` along ``self.dim`` and scale by ``self.gamma``."""
        return nn_func.normalize(x, dim=self.dim) * self.scale * self.gamma


class FeedForward(nn.Module):
    """Pre-norm GELU feed-forward network matching BS-RoFormer state keys."""

    def __init__(
        self,
        dim: int,
        mult: int = 4,
        dropout: float = 0.0,
        dim_out: int | None = None,
    ) -> None:
        super().__init__()
        out_dim = dim if dim_out is None else dim_out
        dim_inner = int(dim * mult)
        self.activation = nn.GELU()
        self.net = nn.Sequential(
            RMSNorm(dim),
            nn.Linear(dim, dim_inner),
            self.activation,
            nn.Dropout(dropout),
            nn.Linear(dim_inner, out_dim),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Apply the feed-forward block."""
        return self.net(x)


class Attention(nn.Module):
    """Multi-head gated rotary self-attention matching Beat This! weights."""

    def __init__(
        self,
        dim: int,
        heads: int = 8,
        dim_head: int = 64,
        dropout: float = 0.0,
        rotary_embed: RotaryEmbedding | None = None,
        gating: bool = True,
    ) -> None:
        super().__init__()
        self.heads = int(heads)
        self.dim_head = int(dim_head)
        self.dropout = float(dropout)
        dim_inner = self.heads * self.dim_head

        self.rotary_embed = rotary_embed
        self.norm = RMSNorm(dim)
        self.to_qkv = nn.Linear(dim, dim_inner * 3, bias=False)
        self.to_gates: nn.Linear | None = nn.Linear(dim, self.heads) if gating else None
        self.to_out = nn.Sequential(
            nn.Linear(dim_inner, dim, bias=False),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Run gated rotary self-attention over ``x``."""
        x = self.norm(x)
        batch, seq_len, _ = x.shape
        qkv = (
            self.to_qkv(x)
            .reshape(batch, seq_len, 3, self.heads, self.dim_head)
            .permute(2, 0, 3, 1, 4)
        )
        q, k, v = qkv[0], qkv[1], qkv[2]

        if self.rotary_embed is not None:
            q = self.rotary_embed.rotate_queries_or_keys(q)
            k = self.rotary_embed.rotate_queries_or_keys(k)

        out = nn_func.scaled_dot_product_attention(
            q, k, v, dropout_p=self.dropout if self.training else 0.0
        )

        if self.to_gates is not None:
            gates = self.to_gates(x).transpose(1, 2).unsqueeze(-1).sigmoid()
            out = out * gates

        out = out.transpose(1, 2).reshape(batch, seq_len, self.heads * self.dim_head)
        return self.to_out(out)


class Transformer(nn.Module):
    """Stack of rotary attention and feed-forward residual blocks."""

    def __init__(
        self,
        *,
        dim: int,
        depth: int,
        dim_head: int = 32,
        heads: int = 16,
        attn_dropout: float = 0.1,
        ff_dropout: float = 0.1,
        ff_mult: int = 4,
        norm_output: bool = True,
        rotary_embed: RotaryEmbedding | None = None,
        gating: bool = True,
    ) -> None:
        super().__init__()
        self.layers = nn.ModuleList(
            [
                nn.ModuleList(
                    [
                        Attention(
                            dim=dim,
                            dim_head=dim_head,
                            heads=heads,
                            dropout=attn_dropout,
                            rotary_embed=rotary_embed,
                            gating=gating,
                        ),
                        FeedForward(dim=dim, mult=ff_mult, dropout=ff_dropout),
                    ]
                )
                for _ in range(depth)
            ]
        )
        self.norm: nn.Module = RMSNorm(dim) if norm_output else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Apply all transformer layers sequentially."""
        for layer in self.layers:
            attn, ff = layer  # type: ignore[misc]
            x = attn(x) + x
            x = ff(x) + x
        return self.norm(x)


class PartialFTTransformer(nn.Module):
    """Alternating frequency-axis and time-axis rotary transformer block."""

    def __init__(
        self,
        dim: int,
        dim_head: int,
        n_head: int,
        rotary_embed: RotaryEmbedding,
        dropout: float,
    ) -> None:
        super().__init__()
        if dim % dim_head != 0 or dim // dim_head != n_head:
            raise ValueError(
                f"Expected dim == n_head * dim_head, got dim={dim}, "
                f"n_head={n_head}, dim_head={dim_head}"
            )
        self.attnF = Attention(
            dim,
            heads=n_head,
            dim_head=dim_head,
            dropout=dropout,
            rotary_embed=rotary_embed,
        )
        self.ffF = FeedForward(dim, dropout=dropout)
        self.attnT = Attention(
            dim,
            heads=n_head,
            dim_head=dim_head,
            dropout=dropout,
            rotary_embed=rotary_embed,
        )
        self.ffT = FeedForward(dim, dropout=dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Apply frequency-axis then time-axis attention to ``(B, C, F, T)``."""
        batch, channels, freqs, time = x.shape
        x = x.permute(0, 3, 2, 1).reshape(batch * time, freqs, channels)
        x = x + self.attnF(x)
        x = x + self.ffF(x)
        x = (
            x.reshape(batch, time, freqs, channels)
            .permute(0, 2, 1, 3)
            .reshape(batch * freqs, time, channels)
        )
        x = x + self.attnT(x)
        x = x + self.ffT(x)
        return x.reshape(batch, freqs, time, channels).permute(0, 3, 1, 2)


class SumHead(nn.Module):
    """Beat + downbeat logit head where ``beat_logit = raw_beat + downbeat``."""

    def __init__(self, input_dim: int) -> None:
        super().__init__()
        self.beat_downbeat_lin = nn.Linear(input_dim, 2)

    def forward(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        """Compute framewise beat and downbeat logits."""
        beat_downbeat = self.beat_downbeat_lin(x)
        beat = beat_downbeat[..., 0]
        downbeat = beat_downbeat[..., 1]
        if hasattr(
            torch.amp, "is_autocast_available"
        ) and not torch.amp.is_autocast_available(beat.device.type):
            disable_autocast: contextlib.AbstractContextManager[Any] = (
                contextlib.nullcontext()
            )
        else:
            disable_autocast = torch.autocast(beat.device.type, enabled=False)
        with disable_autocast:
            beat = beat.float() + downbeat.float()
        return {"beat": beat, "downbeat": downbeat}


class Head(nn.Module):
    """Independent beat and downbeat linear projection head."""

    def __init__(self, input_dim: int) -> None:
        super().__init__()
        self.beat_downbeat_lin = nn.Linear(input_dim, 2)

    def forward(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        """Compute independent framewise beat and downbeat logits."""
        beat_downbeat = self.beat_downbeat_lin(x)
        return {"beat": beat_downbeat[..., 0], "downbeat": beat_downbeat[..., 1]}


__all__ = [
    "Attention",
    "ConcatFreqChannels",
    "FeedForward",
    "Head",
    "PartialFTTransformer",
    "Permute",
    "RMSNorm",
    "RotaryEmbedding",
    "SumHead",
    "Transformer",
    "Unsqueeze",
    "rotate_half",
]
