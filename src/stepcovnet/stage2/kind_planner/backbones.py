"""Orthogonal bidirectional sequence backbones and style-dropout FiLM for Stage-2A."""

from __future__ import annotations

import math

import torch
from torch import nn
from torch.nn import functional as fn

from stepcovnet.nn import deltanet

SUPPORTED_ARCHS: tuple[str, ...] = ("conformer", "bi_deltanet")


def validate_arch(arch: str) -> str:
    """Validate and normalize a Stage-2A sequence backbone identifier."""
    norm = str(arch).strip().lower()
    if norm not in SUPPORTED_ARCHS:
        raise ValueError(
            f"Unsupported Stage-2A arch {arch!r}; expected one of {SUPPORTED_ARCHS}"
        )
    return norm


def validate_style_cond_dropout_prob(prob: float) -> float:
    """Validate style-conditioning dropout probability in ``[0.0, 1.0)``."""
    fval = float(prob)
    if not math.isfinite(fval) or not (0.0 <= fval < 1.0):
        raise ValueError(
            f"style_cond_dropout_prob must be finite and in [0.0, 1.0), got {prob!r}"
        )
    return fval


def compute_batch_style_cond(
    kind: torch.Tensor,
    is_jump: torch.Tensor,
    valid_mask: torch.Tensor,
) -> torch.Tensor:
    """Compute per-chart ``[hs_rate, jmp_rate]`` targets over valid steps only.

    Zero host syncs (no ``.item()``) and exact tail-padding invariance even when
    padded slots contain arbitrary non-negative ``kind`` values.

    Args:
        kind: Int tensor ``(B, T)`` with ``2`` marking hold starts and ``<0`` ignored.
        is_jump: Float/bool tensor ``(B, T)`` marking jump steps.
        valid_mask: Bool tensor ``(B, T)`` marking valid steps.

    Returns:
        Float32 tensor ``(B, 2)`` containing ``[hs_rate, jmp_rate]``.
    """
    vm_bool = valid_mask.to(dtype=torch.bool)
    kind_valid = ((kind >= 0) & vm_bool).to(dtype=torch.float32)
    kind_denom = kind_valid.sum(dim=1).clamp_min(1.0)
    hs_rate = ((kind == 2).to(dtype=torch.float32) * kind_valid).sum(dim=1) / kind_denom

    v_f = vm_bool.to(dtype=torch.float32)
    v_denom = v_f.sum(dim=1).clamp_min(1.0)
    jmp_rate = (is_jump.to(dtype=torch.float32) * v_f).sum(dim=1) / v_denom
    return torch.stack([hs_rate, jmp_rate], dim=1)


class StyleFiLM(nn.Module):
    """Bias-free style-dropout FiLM conditioning on ``(hs_rate, jmp_rate)``.

    Because both linear projections are bias-free and the final projection is
    zero-initialized, unconditioned eval (``style_cond=None`` or zero vector)
    and dropped training samples execute an exact identity transform on valid
    positions. Fully ``torch.compile``-safe with zero host syncs.
    """

    def __init__(self, d_model: int) -> None:
        super().__init__()
        self.fc1 = nn.Linear(2, d_model, bias=False)
        self.fc2 = nn.Linear(d_model, 2 * d_model, bias=False)
        nn.init.zeros_(self.fc2.weight)

    def forward(
        self,
        x: torch.Tensor,
        valid_mask: torch.Tensor,
        style_cond: torch.Tensor | None = None,
        *,
        dropout_prob: float = 0.0,
    ) -> torch.Tensor:
        """Apply masked FiLM modulation to hidden states ``(B, T, D)``."""
        mask_f = valid_mask.to(dtype=x.dtype).unsqueeze(-1)
        if style_cond is None:
            return x * mask_f
        sc = style_cond.to(device=x.device, dtype=x.dtype)
        if self.training and dropout_prob > 0.0:
            keep = (
                torch.rand((sc.shape[0], 1), device=sc.device, dtype=sc.dtype)
                >= float(dropout_prob)
            ).to(dtype=sc.dtype)
            sc = sc * keep
        gamma, beta = self.fc2(fn.silu(self.fc1(sc))).chunk(2, dim=-1)
        return (x * (1.0 + gamma.unsqueeze(1)) + beta.unsqueeze(1)) * mask_f


class BiDeltaNetBlock(nn.Module):
    """Tail-padding-invariant residual Bidirectional Gated DeltaNet + SwiGLU block.

    Reuses :func:`stepcovnet.nn.deltanet.bidirectional_gated_deltanet_forward`
    for fused CUDA ``fla-core`` scans with pure-PyTorch ``torch.compile``-safe
    chunked WY fallback on CPU/TPU.
    """

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        ffn_dim: int,
        dropout: float,
    ) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(d_model)
        self.dn_fwd = deltanet.ChunkedGatedDeltaNet(
            d_model=d_model,
            n_heads=n_heads,
            dropout=dropout,
        )
        self.dn_bwd = deltanet.ChunkedGatedDeltaNet(
            d_model=d_model,
            n_heads=n_heads,
            dropout=dropout,
        )
        self.out_proj = nn.Linear(2 * d_model, d_model, bias=False)
        self.drop1 = nn.Dropout(dropout)

        self.norm2 = nn.LayerNorm(d_model)
        self.ffn_gate = nn.Linear(d_model, 2 * ffn_dim, bias=False)
        self.ffn_down = nn.Linear(ffn_dim, d_model, bias=False)
        self.drop2 = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, *, valid_mask: torch.Tensor) -> torch.Tensor:
        """Apply head-packed bidirectional DeltaNet and SwiGLU residual updates."""
        mask_3d = valid_mask.to(dtype=x.dtype).unsqueeze(-1)
        h = self.norm1(x) * mask_3d
        y_fwd, y_bwd = deltanet.bidirectional_gated_deltanet_forward(
            self.dn_fwd,
            self.dn_bwd,
            h,
            valid_mask=valid_mask,
        )
        x = (x + self.drop1(self.out_proj(torch.cat([y_fwd, y_bwd], dim=-1)))) * mask_3d
        f_a, f_g = self.ffn_gate(self.norm2(x)).chunk(2, dim=-1)
        return (x + self.drop2(self.ffn_down(fn.silu(f_g) * f_a))) * mask_3d


class BiDeltaNetStack(nn.Module):
    """Stack of tail-padding-invariant :class:`BiDeltaNetBlock` layers."""

    def __init__(
        self,
        *,
        d_model: int,
        n_heads: int,
        n_layers: int,
        ffn_dim: int,
        dropout: float,
    ) -> None:
        super().__init__()
        self.layers = nn.ModuleList(
            [
                BiDeltaNetBlock(
                    d_model=d_model,
                    n_heads=n_heads,
                    ffn_dim=ffn_dim,
                    dropout=dropout,
                )
                for _ in range(int(n_layers))
            ]
        )

    def forward(self, x: torch.Tensor, *, valid_mask: torch.Tensor) -> torch.Tensor:
        """Run all residual BiDeltaNet blocks sequentially."""
        for layer in self.layers:
            x = layer(x, valid_mask=valid_mask)
        return x


__all__ = [
    "BiDeltaNetBlock",
    "BiDeltaNetStack",
    "SUPPORTED_ARCHS",
    "StyleFiLM",
    "compute_batch_style_cond",
    "validate_arch",
    "validate_style_cond_dropout_prob",
]
