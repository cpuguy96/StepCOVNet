"""Macaron-Conformer convolution modules and AdaLN-Zero BiGLA/DeltaNet blocks."""

from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as nn_func

from stepcovnet.stage1.models.baselines import transformer
from stepcovnet.stage1.models.families import attention_blocks, common
from stepcovnet.stage2.models.families import deltanet
from stepcovnet.stage2.models.families import gla as gla_model


def build_bigla_conformer_blocks(
    d_model: int,
    n_heads: int,
    cond_dim: int,
    *,
    n_layers: int,
    conformer_interval: int,
    gla_chunk_size: int,
    dropout_rate: float,
    drop_path_rate: float,
    force_conformer: bool = False,
    use_deltanet: bool = False,
) -> nn.ModuleList:
    """Build interleaved Bidirectional GLA/DeltaNet and RoPE-Conformer blocks.

    Args:
        d_model: Beat-level hidden width.
        n_heads: Attention/recurrence head count dividing ``d_model``.
        cond_dim: Conditioning bottleneck width.
        n_layers: Total number of blocks.
        conformer_interval: Insert a RoPE-Conformer block every ``k`` layers
            (``0`` uses bidirectional recurrence for all layers).
        gla_chunk_size: Chunk length for Bidirectional GLA or DeltaNet.
        dropout_rate: Intra-block dropout rate.
        drop_path_rate: Linearly scaled stochastic depth rate at final block.
        force_conformer: Use RoPE-Conformer for every layer when True.
        use_deltanet: Use Bidirectional WY Gated DeltaNet instead of GLA for
            non-Conformer layers when True.

    Returns:
        :class:`torch.nn.ModuleList` of ``n_layers`` beat-level blocks.
    """
    dp_rates = [
        drop_path_rate * float(idx) / float(max(1, n_layers - 1))
        if n_layers > 1
        else drop_path_rate
        for idx in range(n_layers)
    ]
    blocks: list[nn.Module] = []
    for idx in range(n_layers):
        use_conformer = force_conformer or (
            conformer_interval > 0 and (idx + 1) % conformer_interval == 0
        )
        if use_conformer:
            blocks.append(
                AdaLNZeroConformerBlock(
                    d_model,
                    n_heads,
                    cond_dim,
                    conv_kernel_size=9,
                    dropout=dropout_rate,
                    drop_path=dp_rates[idx],
                )
            )
        elif use_deltanet:
            blocks.append(
                AdaLNZeroBiDeltaBlock(
                    d_model,
                    n_heads,
                    cond_dim,
                    conv_kernel_size=7,
                    chunk_size=gla_chunk_size,
                    dropout=dropout_rate,
                    drop_path=dp_rates[idx],
                )
            )
        else:
            blocks.append(
                AdaLNZeroBiGLABlock(
                    d_model,
                    n_heads,
                    cond_dim,
                    conv_kernel_size=7,
                    chunk_size=gla_chunk_size,
                    dropout=dropout_rate,
                    drop_path=dp_rates[idx],
                )
            )
    return nn.ModuleList(blocks)


class ConformerConvModule(nn.Module):
    """Mask-safe Conformer depthwise-separable GLU conv module."""

    def __init__(
        self,
        d_model: int,
        *,
        kernel_size: int = 9,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.d_model = int(d_model)
        self.kernel_size = int(kernel_size)
        padding = (self.kernel_size - 1) // 2
        self.pw_in = nn.Linear(self.d_model, 2 * self.d_model, bias=False)
        self.dw = nn.Conv1d(
            self.d_model,
            self.d_model,
            kernel_size=self.kernel_size,
            padding=padding,
            groups=self.d_model,
            bias=False,
        )
        self.norm = transformer.ItgptRmsNorm(self.d_model)
        self.pw_out = nn.Linear(self.d_model, self.d_model, bias=False)
        self.drop = nn.Dropout(float(dropout))
        common.init_linear_or_conv(self.pw_in)
        common.init_linear_or_conv(self.dw)
        common.init_linear_or_conv(self.pw_out)

    def forward(self, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        """Apply masked Conformer conv module to ``(B, L, d_model)``.

        Args:
            x: Pre-normalized sequence ``(B, L, d_model)``.
            mask: Float mask ``(B, L, 1)``.

        Returns:
            Output tensor ``(B, L, d_model)`` zeroed on padded beats.
        """
        m = mask.to(x.dtype)
        val, gate = self.pw_in(x).chunk(2, dim=-1)
        h = (val * torch.sigmoid(gate)) * m
        h = common.depthwise_conv1d(self.dw, h.transpose(1, 2)).transpose(1, 2) * m
        h = nn_func.silu(self.norm(h)) * m
        return self.drop(self.pw_out(h)) * m


class AdaLNZeroConformerBlock(nn.Module):
    """Macaron RoPE-Conformer block with AdaLN-Zero conditioning and DropPath."""

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        cond_dim: int,
        *,
        conv_kernel_size: int = 9,
        dropout: float = 0.1,
        drop_path: float = 0.0,
    ) -> None:
        super().__init__()
        self.d_model = int(d_model)
        self.norm_ff1 = transformer.ItgptRmsNorm(self.d_model)
        self.ff1 = transformer.ItgptFFN(self.d_model, dropout)
        self.norm_attn = transformer.ItgptRmsNorm(self.d_model)
        self.attn = attention_blocks.MaskedMultiHeadSelfAttention(
            self.d_model, n_heads, dropout, use_rope=True
        )
        self.norm_conv = transformer.ItgptRmsNorm(self.d_model)
        self.conv = ConformerConvModule(
            self.d_model, kernel_size=conv_kernel_size, dropout=dropout
        )
        self.norm_ff2 = transformer.ItgptRmsNorm(self.d_model)
        self.ff2 = transformer.ItgptFFN(self.d_model, dropout)
        self.final_norm = transformer.ItgptRmsNorm(self.d_model)
        self.drop_path = common.DropPath(drop_path)
        self.ada_proj = nn.Linear(int(cond_dim), 12 * self.d_model)
        nn.init.zeros_(self.ada_proj.weight)
        nn.init.zeros_(self.ada_proj.bias)
        with torch.no_grad():
            for gate_idx in (2, 5, 8, 11):
                self.ada_proj.bias[
                    gate_idx * self.d_model : (gate_idx + 1) * self.d_model
                ].fill_(1.0)

    def forward(
        self,
        x: torch.Tensor,
        cond: torch.Tensor,
        *,
        valid_mask: torch.Tensor,
        attn_mask: torch.Tensor,
    ) -> torch.Tensor:
        """Apply Macaron FFN -> RoPE-Attention -> Conv -> Macaron FFN.

        Args:
            x: Beat features ``(B, T, d_model)``.
            cond: Conditioning vector ``(B, cond_dim)``.
            valid_mask: Boolean valid-beat mask ``(B, T)``.
            attn_mask: Boolean SDPA mask ``(B, 1, T, T)``.

        Returns:
            Updated beat features ``(B, T, d_model)``.
        """
        vm_f = valid_mask.to(dtype=x.dtype).unsqueeze(-1)
        (
            s_ff1,
            b_ff1,
            g_ff1,
            s_at,
            b_at,
            g_at,
            s_cv,
            b_cv,
            g_cv,
            s_ff2,
            b_ff2,
            g_ff2,
        ) = self.ada_proj(cond.to(x.dtype)).unsqueeze(1).chunk(12, dim=-1)

        h1 = (self.norm_ff1(x) * (1.0 + s_ff1) + b_ff1) * vm_f
        x = (x + self.drop_path(0.5 * g_ff1 * (self.ff1(h1) * vm_f))) * vm_f

        h2 = (self.norm_attn(x) * (1.0 + s_at) + b_at) * vm_f
        x = (
            x + self.drop_path(g_at * (self.attn(h2, attn_mask=attn_mask) * vm_f))
        ) * vm_f

        h3 = (self.norm_conv(x) * (1.0 + s_cv) + b_cv) * vm_f
        x = (x + self.drop_path(g_cv * self.conv(h3, vm_f))) * vm_f

        h4 = (self.norm_ff2(x) * (1.0 + s_ff2) + b_ff2) * vm_f
        x = (x + self.drop_path(0.5 * g_ff2 * (self.ff2(h4) * vm_f))) * vm_f
        return self.final_norm(x) * vm_f


class BaseAdaLNZeroBiConformerBlock(nn.Module):
    """Shared AdaLN-Zero bidirectional sequence mixer -> Conformer Conv -> FFN."""

    def __init__(
        self,
        d_model: int,
        cond_dim: int,
        *,
        conv_kernel_size: int = 7,
        dropout: float = 0.1,
        drop_path: float = 0.0,
    ) -> None:
        super().__init__()
        self.d_model = int(d_model)
        self.norm_conv = transformer.ItgptRmsNorm(self.d_model)
        self.conv = ConformerConvModule(
            self.d_model, kernel_size=conv_kernel_size, dropout=dropout
        )
        self.norm_ff = transformer.ItgptRmsNorm(self.d_model)
        self.ffn = transformer.ItgptFFN(self.d_model, dropout)
        self.final_norm = transformer.ItgptRmsNorm(self.d_model)
        self.drop_path = common.DropPath(drop_path)
        self.ada_proj = nn.Linear(int(cond_dim), 9 * self.d_model)
        nn.init.zeros_(self.ada_proj.weight)
        nn.init.zeros_(self.ada_proj.bias)
        with torch.no_grad():
            for gate_idx in (2, 5, 8):
                self.ada_proj.bias[
                    gate_idx * self.d_model : (gate_idx + 1) * self.d_model
                ].fill_(1.0)

    def _apply_bi_mixer(
        self,
        h1: torch.Tensor,
        valid_mask: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Run forward and backward sequence mixer branches on normalized input."""
        raise NotImplementedError

    def _forward_with_norm(
        self,
        x: torch.Tensor,
        cond: torch.Tensor,
        *,
        valid_mask: torch.Tensor,
        norm_mixer: nn.Module,
    ) -> torch.Tensor:
        """Apply AdaLN-Zero bidirectional mixer -> Conformer Conv -> FFN."""
        vm_f = valid_mask.to(dtype=x.dtype).unsqueeze(-1)
        s1, b1, g1, s2, b2, g2, s3, b3, g3 = (
            self.ada_proj(cond.to(x.dtype)).unsqueeze(1).chunk(9, dim=-1)
        )

        h1 = (norm_mixer(x) * (1.0 + s1) + b1) * vm_f
        fwd_out, bwd_out = self._apply_bi_mixer(h1, valid_mask)
        bi_out = 0.5 * (fwd_out + bwd_out) * vm_f
        x = (x + self.drop_path(g1 * bi_out)) * vm_f

        h2 = (self.norm_conv(x) * (1.0 + s2) + b2) * vm_f
        common.mark_dynamic_dims(h2, (0, 1))
        common.mark_dynamic_dims(vm_f, (0, 1))
        x = (x + self.drop_path(g2 * self.conv(h2, vm_f))) * vm_f

        h3 = (self.norm_ff(x) * (1.0 + s3) + b3) * vm_f
        common.mark_dynamic_dims(h3, (0, 1))
        x = (x + self.drop_path(g3 * (self.ffn(h3) * vm_f))) * vm_f
        return self.final_norm(x) * vm_f


class AdaLNZeroBiGLABlock(BaseAdaLNZeroBiConformerBlock):
    """Bidirectional Chunked GLA + Conformer Conv + FFN block with AdaLN-Zero."""

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        cond_dim: int,
        *,
        conv_kernel_size: int = 7,
        chunk_size: int = 16,
        dropout: float = 0.1,
        drop_path: float = 0.0,
    ) -> None:
        super().__init__(
            d_model,
            cond_dim,
            conv_kernel_size=conv_kernel_size,
            dropout=dropout,
            drop_path=drop_path,
        )
        self.norm_gla = transformer.ItgptRmsNorm(self.d_model)
        self.gla_fwd = gla_model.ChunkedGatedLinearAttention(
            d_model=self.d_model,
            n_heads=n_heads,
            chunk_size=chunk_size,
            dropout=dropout,
        )
        self.gla_bwd = gla_model.ChunkedGatedLinearAttention(
            d_model=self.d_model,
            n_heads=n_heads,
            chunk_size=chunk_size,
            dropout=dropout,
        )

    def _apply_bi_mixer(
        self,
        h1: torch.Tensor,
        valid_mask: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Run head-packed forward and backward GLA branches."""
        return gla_model.bidirectional_chunked_gla_forward(
            self.gla_fwd,
            self.gla_bwd,
            h1,
            valid_mask=valid_mask,
        )

    def forward(
        self,
        x: torch.Tensor,
        cond: torch.Tensor,
        *,
        valid_mask: torch.Tensor,
        attn_mask: torch.Tensor,
    ) -> torch.Tensor:
        """Apply Bidirectional GLA -> Conformer Conv -> FFN.

        Args:
            x: Beat features ``(B, T, d_model)``.
            cond: Conditioning vector ``(B, cond_dim)``.
            valid_mask: Boolean valid-beat mask ``(B, T)``.
            attn_mask: Unused SDPA mask (kept for uniform block dispatch).

        Returns:
            Updated beat features ``(B, T, d_model)``.
        """
        del attn_mask
        return self._forward_with_norm(
            x,
            cond,
            valid_mask=valid_mask,
            norm_mixer=self.norm_gla,
        )


class AdaLNZeroBiDeltaBlock(BaseAdaLNZeroBiConformerBlock):
    """Bidirectional WY Gated DeltaNet + Conformer Conv + FFN block."""

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        cond_dim: int,
        *,
        conv_kernel_size: int = 7,
        chunk_size: int = 32,
        dropout: float = 0.1,
        drop_path: float = 0.0,
    ) -> None:
        super().__init__(
            d_model,
            cond_dim,
            conv_kernel_size=conv_kernel_size,
            dropout=dropout,
            drop_path=drop_path,
        )
        self.norm_delta = transformer.ItgptRmsNorm(self.d_model)
        self.delta_fwd = deltanet.ChunkedGatedDeltaNet(
            d_model=self.d_model,
            n_heads=n_heads,
            chunk_size=chunk_size,
            dropout=dropout,
        )
        self.delta_bwd = deltanet.ChunkedGatedDeltaNet(
            d_model=self.d_model,
            n_heads=n_heads,
            chunk_size=chunk_size,
            dropout=dropout,
        )

    def _apply_bi_mixer(
        self,
        h1: torch.Tensor,
        valid_mask: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Run head-packed forward and backward WY Gated DeltaNet branches."""
        return deltanet.bidirectional_gated_deltanet_forward(
            self.delta_fwd,
            self.delta_bwd,
            h1,
            valid_mask=valid_mask,
        )

    def forward(
        self,
        x: torch.Tensor,
        cond: torch.Tensor,
        *,
        valid_mask: torch.Tensor,
        attn_mask: torch.Tensor,
    ) -> torch.Tensor:
        """Apply Bidirectional WY Gated DeltaNet -> Conformer Conv -> FFN.

        Args:
            x: Beat features ``(B, T, d_model)``.
            cond: Conditioning vector ``(B, cond_dim)``.
            valid_mask: Boolean valid-beat mask ``(B, T)``.
            attn_mask: Unused SDPA mask (kept for uniform block dispatch).

        Returns:
            Updated beat features ``(B, T, d_model)``.
        """
        del attn_mask
        return self._forward_with_norm(
            x,
            cond,
            valid_mask=valid_mask,
            norm_mixer=self.norm_delta,
        )


__all__ = [
    "ConformerConvModule",
    "AdaLNZeroConformerBlock",
    "BaseAdaLNZeroBiConformerBlock",
    "AdaLNZeroBiGLABlock",
    "AdaLNZeroBiDeltaBlock",
    "build_bigla_conformer_blocks",
]
