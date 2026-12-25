"""Shared pre-norm Transformer encoder blocks backed by PyTorch SDPA."""

from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as nn_func

from stepcovnet.nn import norms

ItgptRmsNorm = norms.ItgptRmsNorm
RmsNorm = norms.RmsNorm

__all__ = [
    "ItgptEncoderBlock",
    "ItgptFFN",
    "ItgptMultiHeadSelfAttention",
    "ItgptNormlessEncoderBlock",
    "ItgptRmsNorm",
    "RmsNorm",
]


def _init_linear(module: nn.Linear) -> None:
    """Apply Xavier uniform weights and zero bias to a linear layer.

    Args:
        module: Linear layer to initialize in place.
    """
    nn.init.xavier_uniform_(module.weight)
    nn.init.zeros_(module.bias)


class ItgptFFN(nn.Module):
    """GELU MLP with residual dropout (ITGPT ``FFN``).

    Attributes:
        dense1: First expansion linear layer.
        drop1: Hidden activation dropout layer.
        dense2: Output projection linear layer.
        drop2: Output dropout layer.
    """

    def __init__(self, d_model: int, dropout: float) -> None:
        """Initialize the GELU MLP layers.

        Args:
            d_model: Model width.
            dropout: Dropout rate.
        """
        super().__init__()
        hidden = 4 * d_model
        self.dense1 = nn.Linear(d_model, hidden)
        self.drop1 = nn.Dropout(dropout)
        self.dense2 = nn.Linear(hidden, d_model)
        self.drop2 = nn.Dropout(dropout)
        _init_linear(self.dense1)
        _init_linear(self.dense2)

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        """Apply the GELU MLP.

        Args:
            inputs: ``(..., d_model)``.

        Returns:
            Same shape as ``inputs``.
        """
        hidden = self.drop1(nn_func.gelu(self.dense1(inputs)))
        return self.drop2(self.dense2(hidden))


class ItgptMultiHeadSelfAttention(nn.Module):
    """Bidirectional multi-head self-attention backed by PyTorch SDPA.

    Attributes:
        d_model: Model width.
        n_heads: Attention head count dividing ``d_model``.
        head_dim: Per-head width ``d_model // n_heads``.
        dropout: Attention weight dropout rate.
        q_proj: Query projection layer.
        k_proj: Key projection layer.
        v_proj: Value projection layer.
        out_proj: Output projection layer.
    """

    def __init__(self, d_model: int, n_heads: int, dropout: float) -> None:
        """Initialize bidirectional SDPA attention projections.

        Args:
            d_model: Model width.
            n_heads: Attention head count dividing ``d_model``.
            dropout: Attention weight dropout rate.
        """
        super().__init__()
        self.d_model = int(d_model)
        self.n_heads = int(n_heads)
        self.head_dim = self.d_model // self.n_heads
        self.dropout = float(dropout)
        self.q_proj = nn.Linear(self.d_model, self.d_model)
        self.k_proj = nn.Linear(self.d_model, self.d_model)
        self.v_proj = nn.Linear(self.d_model, self.d_model)
        self.out_proj = nn.Linear(self.d_model, self.d_model)
        for proj in (self.q_proj, self.k_proj, self.v_proj, self.out_proj):
            _init_linear(proj)

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        """Apply bidirectional self-attention.

        Args:
            inputs: ``(batch, seq_len, d_model)``.

        Returns:
            Tensor with shape ``(batch, seq_len, d_model)``.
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
        dropout_p = self.dropout if self.training else 0.0
        attn_out = nn_func.scaled_dot_product_attention(
            q,
            k,
            v,
            dropout_p=dropout_p,
            is_causal=False,
        )
        merged = (
            attn_out.transpose(1, 2)
            .contiguous()
            .view(batch_size, seq_len, self.d_model)
        )
        return self.out_proj(merged)


class ItgptEncoderBlock(nn.Module):
    """Pre-norm bidirectional self-attention block (ITGPT ``EncoderBlock``).

    Attributes:
        ln1: Pre-attention RMSNorm.
        attn: Multi-head self-attention module.
        ln2: Pre-FFN RMSNorm.
        ffn: Feed-forward network.
    """

    def __init__(self, d_model: int, n_heads: int, dropout: float) -> None:
        """Initialize a pre-norm attention + FFN block.

        Args:
            d_model: Model width.
            n_heads: Attention heads.
            dropout: Dropout rate.
        """
        super().__init__()
        self.ln1 = ItgptRmsNorm(d_model)
        self.attn = ItgptMultiHeadSelfAttention(d_model, n_heads, dropout)
        self.ln2 = ItgptRmsNorm(d_model)
        self.ffn = ItgptFFN(d_model, dropout)

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        """Apply pre-norm attention + FFN.

        Args:
            inputs: ``(batch, time, d_model)``.

        Returns:
            Same shape as ``inputs``.
        """
        hidden = inputs + self.attn(self.ln1(inputs))
        return hidden + self.ffn(self.ln2(hidden))


class ItgptNormlessEncoderBlock(nn.Module):
    """ITGPT ``NormlessEncoderBlock`` (attention then RMSNorm FFN).

    Attributes:
        attn: Multi-head self-attention module.
        ffn: Feed-forward network.
        norm: Pre-FFN RMSNorm.
    """

    def __init__(self, d_model: int, n_heads: int, dropout: float) -> None:
        """Initialize attention then RMSNorm + FFN block.

        Args:
            d_model: Model width.
            n_heads: Attention heads.
            dropout: Dropout rate.
        """
        super().__init__()
        self.attn = ItgptMultiHeadSelfAttention(d_model, n_heads, dropout)
        self.ffn = ItgptFFN(d_model, dropout)
        self.norm = ItgptRmsNorm(d_model)

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        """Apply attention then RMSNorm + FFN.

        Args:
            inputs: ``(batch, time, d_model)``.

        Returns:
            Same shape as ``inputs``.
        """
        attended = inputs + self.attn(inputs)
        return attended + self.ffn(self.norm(attended))
