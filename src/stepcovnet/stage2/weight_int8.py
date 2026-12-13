"""Weight-only INT8 per-channel quantization and linear dispatch for eval."""

from __future__ import annotations

import contextlib
from collections.abc import Iterator, Sequence
from typing import Any

import torch
from torch import nn

_DEFAULT_MIN_WEIGHT_NUMEL = 1024
_FFN_LINEAR_ATTRS = ("dense1", "dense2", "ffn_in", "ffn_out")
_ATTN_LINEAR_ATTRS = ("qkv", "q_proj", "k_proj", "v_proj", "out_proj", "cross_proj")


def quantize_per_channel_int8(
    weight: torch.Tensor,
    *,
    scale_dtype: torch.dtype | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Quantize a 2D weight ``(N, K)`` symmetrically per output channel to INT8.

    Args:
        weight: 2D floating-point weight matrix ``(out_features, in_features)``.
        scale_dtype: Optional dtype for per-channel scales (defaults to ``weight.dtype``).

    Returns:
        Tuple ``(w_int8, scales)`` with shapes ``(N, K)`` (``torch.int8``) and
        ``(N,)`` (``scale_dtype``).
    """
    if weight.ndim != 2:
        raise ValueError(f"Expected 2D weight tensor, got shape {tuple(weight.shape)}")
    eff_scale_dtype = scale_dtype if scale_dtype is not None else weight.dtype
    w_fp32 = weight.detach().float()
    max_abs = w_fp32.abs().amax(dim=1).clamp(min=1e-8)
    scales_fp32 = max_abs / 127.0
    scales = scales_fp32.to(eff_scale_dtype).contiguous()
    q_denom = scales.float().clamp(min=1e-8).unsqueeze(1)
    w_int8 = (
        torch.clamp(torch.round(w_fp32 / q_denom), -127, 127)
        .to(torch.int8)
        .contiguous()
    )
    return w_int8, scales


def int8_weight_linear(
    x: torch.Tensor,
    w_int8: torch.Tensor,
    scales: torch.Tensor,
    bias: torch.Tensor | None = None,
) -> torch.Tensor:
    """Apply ``torch._weight_int8pack_mm`` to arbitrary leading dimensions.

    Args:
        x: Input activation tensor ``(..., in_features)``.
        w_int8: Packed INT8 weight matrix ``(out_features, in_features)``.
        scales: Per-output-channel scale vector ``(out_features,)``.
        bias: Optional additive bias vector ``(out_features,)``.

    Returns:
        Output tensor ``(..., out_features)`` in ``x.dtype``.
    """
    orig_shape = x.shape[:-1]
    in_features = int(x.shape[-1])
    out_features = int(w_int8.shape[0])
    x_2d = x.reshape(-1, in_features).contiguous()
    if int(x_2d.shape[0]) == 0:
        return torch.empty((*orig_shape, out_features), device=x.device, dtype=x.dtype)
    eff_scales = scales if scales.dtype == x_2d.dtype else scales.to(x_2d.dtype)
    out_2d = torch._weight_int8pack_mm(x_2d, w_int8, eff_scales)
    if bias is not None:
        eff_bias = bias if bias.dtype == out_2d.dtype else bias.to(out_2d.dtype)
        out_2d = out_2d + eff_bias
    return out_2d.reshape(*orig_shape, out_features)


class WeightInt8Linear(nn.Module):
    """Eval-only weight-only INT8 linear drop-in replacement for ``nn.Linear``.

    Args:
        linear: Source ``nn.Linear`` module to quantize.
        scale_dtype: Optional dtype for per-channel scales.
        keep_fp_weight: Keep original ``nn.Linear`` reference so ``unwrap()`` or
            training fallback remains lossless (set ``False`` to free FP weights).
    """

    w_int8: torch.Tensor
    scales: torch.Tensor
    bias: torch.Tensor | None

    def __init__(
        self,
        linear: nn.Linear,
        *,
        scale_dtype: torch.dtype | None = None,
        keep_fp_weight: bool = False,
    ) -> None:
        super().__init__()
        self.in_features = int(linear.in_features)
        self.out_features = int(linear.out_features)
        self.keep_fp_weight = bool(keep_fp_weight)
        w_int8, scales = quantize_per_channel_int8(
            linear.weight.data, scale_dtype=scale_dtype
        )
        self.register_buffer("w_int8", w_int8)
        self.register_buffer("scales", scales)
        if linear.bias is not None:
            self.register_buffer("bias", linear.bias.detach().clone())
        else:
            self.register_buffer("bias", None)
        self.fp_linear: nn.Linear | None = linear if self.keep_fp_weight else None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Compute W8A16/W8A32 linear output in ``x.dtype`` during eval."""
        if self.training or torch.is_grad_enabled():
            if self.fp_linear is not None:
                return self.fp_linear(x)
            raise RuntimeError(
                "WeightInt8Linear cannot run in training/grad mode after FP weights were released."
            )
        return int8_weight_linear(x, self.w_int8, self.scales, self.bias)

    def unwrap(self) -> nn.Linear:
        """Restore the original ``nn.Linear`` (or dequantize if FP weights were freed)."""
        if self.fp_linear is not None:
            return self.fp_linear
        restored = nn.Linear(
            self.in_features,
            self.out_features,
            bias=(self.bias is not None),
            device=self.w_int8.device,
            dtype=self.scales.dtype,
        )
        with torch.no_grad():
            restored.weight.copy_(
                self.w_int8.to(self.scales.dtype) * self.scales.unsqueeze(1)
            )
            if self.bias is not None and restored.bias is not None:
                restored.bias.copy_(self.bias.to(self.scales.dtype))
        return restored


def _should_pack_linear_attr(
    parent: nn.Module,
    attr: str,
    *,
    include_attention: bool,
) -> bool:
    if attr in _FFN_LINEAR_ATTRS:
        return True
    if include_attention and attr in _ATTN_LINEAR_ATTRS:
        return True
    return type(parent).__name__ == "ItgptFFN" and attr in ("dense1", "dense2")


def pack_selection_weight_int8(
    model: nn.Module,
    *,
    enabled: bool = True,
    include_attention: bool = False,
    min_numel: int = _DEFAULT_MIN_WEIGHT_NUMEL,
    scale_dtype: torch.dtype | None = None,
    keep_fp_weight: bool = True,
) -> int:
    """Pack or unpack Stage-2 ``eval()`` FFN and K4 linear layers to weight-only INT8.

    Args:
        model: Selection model (should be in ``eval()`` mode when ``enabled=True``).
        enabled: When True, enable INT8 weight packing; when False, restore FP layers.
        include_attention: Also pack attention QKV/out/cross linear projections.
        min_numel: Minimum weight element count required to pack a layer.
        scale_dtype: Optional dtype for per-channel scales.
        keep_fp_weight: Retain original ``nn.Linear`` references for lossless unwrap.

    Returns:
        Number of layers updated.
    """
    updated = 0
    for mod in model.modules():
        set_fn = getattr(mod, "set_weight_int8", None)
        if callable(set_fn):
            in_c = int(getattr(mod, "in_channels", 0))
            out_c = int(getattr(mod, "out_channels", 0))
            eff_numel = 16 * in_c * out_c
            if not enabled:
                if getattr(mod, "use_weight_int8", False):
                    set_fn(False)
                    updated += 1
            elif eff_numel >= int(min_numel) and not getattr(
                mod, "use_weight_int8", False
            ):
                set_fn(True, dtype=scale_dtype)
                updated += 1

    for parent in list(model.modules()):
        for attr, child in list(parent.named_children()):
            if not _should_pack_linear_attr(
                parent, attr, include_attention=include_attention
            ):
                continue
            if enabled:
                if isinstance(child, nn.Linear) and child.weight.numel() >= int(
                    min_numel
                ):
                    setattr(
                        parent,
                        attr,
                        WeightInt8Linear(
                            child,
                            scale_dtype=scale_dtype,
                            keep_fp_weight=keep_fp_weight,
                        ),
                    )
                    updated += 1
            elif isinstance(child, WeightInt8Linear):
                setattr(parent, attr, child.unwrap())
                updated += 1
    return updated


@contextlib.contextmanager
def selection_weight_int8_scope(
    models_seq: Sequence[nn.Module],
    *,
    enabled: bool,
    include_attention: bool = False,
    min_numel: int = _DEFAULT_MIN_WEIGHT_NUMEL,
    scale_dtype: torch.dtype | None = None,
    keep_fp_weight: bool = True,
) -> Iterator[None]:
    """Temporarily enable W8A16 INT8 linear packing across ``models_seq`` if requested."""
    if not enabled:
        yield
        return
    packed_models: list[tuple[nn.Module, list[tuple[Any, bool]]]] = []
    try:
        for mdl in models_seq:
            prev_k4 = [
                (m, bool(getattr(m, "use_weight_int8", False)))
                for m in mdl.modules()
                if callable(getattr(m, "set_weight_int8", None))
            ]
            pack_selection_weight_int8(
                mdl,
                enabled=True,
                include_attention=include_attention,
                min_numel=min_numel,
                scale_dtype=scale_dtype,
                keep_fp_weight=keep_fp_weight,
            )
            packed_models.append((mdl, prev_k4))
        yield
    finally:
        for mdl, prev_k4 in packed_models:
            pack_selection_weight_int8(
                mdl,
                enabled=False,
                include_attention=include_attention,
                min_numel=min_numel,
            )
            for m, was_enabled in prev_k4:
                if was_enabled:
                    m.set_weight_int8(True, dtype=scale_dtype)


__all__ = [
    "WeightInt8Linear",
    "int8_weight_linear",
    "pack_selection_weight_int8",
    "quantize_per_channel_int8",
    "selection_weight_int8_scope",
]
