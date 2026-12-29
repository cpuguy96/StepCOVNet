"""Shared normalization layers with strict zero-grounding invariants."""

from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as nn_func

from stepcovnet import runtime

__all__ = ["ItgptRmsNorm", "RmsNorm", "unit_rms_norm"]


def unit_rms_norm(inputs: torch.Tensor, epsilon: float = 1e-6) -> torch.Tensor:
    """RMSNorm without affine scale, preserving exact zero/-0.0 rows and NaN.

    Args:
        inputs: Activation tensor ``(..., d_model)``.
        epsilon: Stabilizer added inside the square root.

    Returns:
        Unit-scale normalized tensor with the same shape and dtype as ``inputs``.
    """
    in_dtype = inputs.dtype
    x_fp32 = inputs.float()
    # Calling `inputs.any()` before casting avoids allocating a full-size bool mask
    # from `x_fp32` while keeping exact-zero/-0.0 rows at 0.0 and propagating NaN.
    nonzero = inputs.any(dim=-1, keepdim=True)
    inv_rms = torch.rsqrt(
        torch.mean(x_fp32 * x_fp32, dim=-1, keepdim=True) + float(epsilon)
    )
    return torch.where(nonzero, x_fp32 * inv_rms, 0.0).to(in_dtype)


class RmsNorm(nn.Module):
    """RMSNorm matching ITGPT ``nn.RMSNorm`` with exact zero-row preservation.

    Attributes:
        d_model: Feature width along the last dimension.
        epsilon: Stabilizer added inside the square root.
        scale: Learnable per-channel scale parameter.
    """

    def __init__(self, d_model: int, epsilon: float = 1e-6) -> None:
        """Initialize RMSNorm parameters.

        Args:
            d_model: Feature width along the last dimension.
            epsilon: Stabilizer added inside the square root.
        """
        super().__init__()
        self.d_model = int(d_model)
        self.epsilon = float(epsilon)
        self.scale = nn.Parameter(torch.ones(self.d_model, dtype=torch.float32))

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        """Normalize the last dimension while keeping exact-zero rows at zero.

        Args:
            inputs: Activation tensor ``(..., d_model)``.

        Returns:
            Normalized tensor with the same shape and dtype as ``inputs``.
        """
        in_dtype = inputs.dtype
        x_fp32 = inputs.float()
        # Exact-zero tokens (from zero-grounded silence_negative or padding) have
        # d(RMSNorm)/dx = 1/sqrt(eps) = 1e3, which compounds to 1e15 per Conformer
        # block (>1e38 Inf/NaN across 4+ blocks in bf16). Calling `inputs.any()`
        # before casting avoids allocating a full-size bool mask from `x_fp32`
        # while keeping exact-zero rows at 0.0 (including -0.0), preserving IEEE-754
        # NaN propagation (`bool(NaN)` is True), and staying bit-identical on non-zeros.
        nonzero = inputs.any(dim=-1, keepdim=True)
        if (
            not torch.compiler.is_compiling()
            and hasattr(nn_func, "rms_norm")
            and not runtime.is_tpu_device(inputs.device)
        ):
            out = nn_func.rms_norm(
                x_fp32,
                (self.d_model,),
                self.scale.float(),
                self.epsilon,
            )
            return torch.where(nonzero, out, 0.0).to(in_dtype)
        inv_rms = torch.rsqrt(
            torch.mean(x_fp32 * x_fp32, dim=-1, keepdim=True) + self.epsilon
        )
        out = x_fp32 * inv_rms * self.scale.float()
        return torch.where(nonzero, out, 0.0).to(in_dtype)


ItgptRmsNorm = RmsNorm
