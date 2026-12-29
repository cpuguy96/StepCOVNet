"""BF16-safe LayerNorm and rotary causal self-attention primitives for ``k4_itgpt``."""

from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as nn_func

from stepcovnet.stage2 import models
from stepcovnet.stage2.models import common as sel_common


class Bf16SafeLayerNorm(nn.LayerNorm):
    """LayerNorm evaluating mean and variance in float32 for TPU/CUDA BF16 safety."""

    def forward(self, input: torch.Tensor) -> torch.Tensor:
        """Apply float32 LayerNorm (or native CUDA FP16 kernel, which accumulates in fp32)."""
        if (
            input.device.type == "cuda"
            and input.dtype == torch.float16
            and (self.weight is None or self.weight.dtype == torch.float16)
            and (self.bias is None or self.bias.dtype == torch.float16)
        ):
            return nn_func.layer_norm(
                input, self.normalized_shape, self.weight, self.bias, self.eps
            )
        w = self.weight.float() if self.weight is not None else None
        b = self.bias.float() if self.bias is not None else None
        out = nn_func.layer_norm(input.float(), self.normalized_shape, w, b, self.eps)
        return out.to(input.dtype)


def build_rope_cos_sin(
    seq_len: int,
    inv_freq: torch.Tensor,
    device: torch.device,
    *,
    dtype: torch.dtype | None = None,
) -> tuple[torch.Tensor, torch.Tensor] | None:
    """Precompute ``(cos, sin)`` rotary tables in fp32, cast once to ``dtype``."""
    rot_pairs = int(inv_freq.numel())
    if rot_pairs == 0 or seq_len <= 0:
        return None
    pos = torch.arange(seq_len, device=device, dtype=inv_freq.dtype)
    angles = torch.outer(pos, inv_freq)
    cos = angles.cos()
    sin = angles.sin()
    if dtype is not None:
        cos = cos.to(dtype)
        sin = sin.to(dtype)
    return cos, sin


def _rotate_with_cos_sin(
    x: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    rot_pairs: int,
) -> torch.Tensor:
    """Rotate leading ``2 * rot_pairs`` channels in ``x.dtype`` using ``(cos, sin)``."""
    rot_dim = rot_pairs * 2
    if cos.dtype != x.dtype:
        cos = cos.to(x.dtype)
    if sin.dtype != x.dtype:
        sin = sin.to(x.dtype)
    x_rot = x[..., :rot_dim].unflatten(-1, (rot_pairs, 2))
    x1, x2 = x_rot.unbind(dim=-1)
    out_rot = torch.stack((x1 * cos - x2 * sin, x1 * sin + x2 * cos), dim=-1).flatten(
        -2
    )
    if rot_dim < int(x.shape[-1]):
        return torch.cat((out_rot, x[..., rot_dim:]), dim=-1)
    return out_rot


def apply_rope(
    x: torch.Tensor,
    inv_freq: torch.Tensor,
    *,
    rope_cos_sin: tuple[torch.Tensor, torch.Tensor] | None = None,
) -> torch.Tensor:
    """Apply rotary position embeddings along sequence axis ``-2`` in ``x.dtype``."""
    rot_pairs = int(inv_freq.numel())
    if rot_pairs == 0:
        return x
    if rope_cos_sin is not None:
        cos, sin = rope_cos_sin
    else:
        seq_len = int(x.shape[-2])
        pos = torch.arange(seq_len, device=x.device, dtype=inv_freq.dtype)
        angles = torch.outer(pos, inv_freq)
        cos = angles.cos().to(x.dtype)
        sin = angles.sin().to(x.dtype)
    return _rotate_with_cos_sin(x, cos, sin, rot_pairs)


def apply_rope_at_pos(
    x: torch.Tensor,
    inv_freq: torch.Tensor,
    pos_idx: int | torch.Tensor,
    *,
    rope_cos_sin: tuple[torch.Tensor, torch.Tensor] | None = None,
) -> torch.Tensor:
    """Apply rotary position embeddings at scalar position ``pos_idx`` in ``x.dtype``."""
    rot_pairs = int(inv_freq.numel())
    if rot_pairs == 0:
        return x
    if rope_cos_sin is not None:
        cos, sin = rope_cos_sin
    else:
        angles = (
            pos_idx.to(device=inv_freq.device, dtype=inv_freq.dtype) * inv_freq
            if isinstance(pos_idx, torch.Tensor)
            else float(pos_idx) * inv_freq
        )
        cos = angles.cos().to(x.dtype)
        sin = angles.sin().to(x.dtype)
    return _rotate_with_cos_sin(x, cos, sin, rot_pairs)


class K4RoPECausalSelfAttention(nn.Module):
    """Full-sequence RoPE causal multi-head self-attention for TPU/CUDA/CPU."""

    inv_freq: torch.Tensor

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        *,
        dropout: float = 0.0,
        rope_theta: float = 10000.0,
    ) -> None:
        super().__init__()
        self.d_model = int(d_model)
        self.n_heads = int(n_heads)
        if self.d_model % self.n_heads != 0:
            raise ValueError(
                f"d_model={self.d_model} must be divisible by n_heads={self.n_heads}"
            )
        self.head_dim = self.d_model // self.n_heads
        self.dropout = float(dropout)
        rot_pairs = self.head_dim // 2
        if rot_pairs > 0:
            inv_freq = 1.0 / (
                float(rope_theta)
                ** (torch.arange(0, rot_pairs, dtype=torch.float32) / float(rot_pairs))
            )
        else:
            inv_freq = torch.empty((0,), dtype=torch.float32)
        self.register_buffer("inv_freq", inv_freq, persistent=False)

        self.qkv = nn.Linear(self.d_model, 3 * self.d_model, bias=False)
        self.out_proj = nn.Linear(self.d_model, self.d_model, bias=False)
        self.out_drop = nn.Dropout(self.dropout)
        models._init_module(self.qkv)
        models._init_module(self.out_proj)

    def forward(
        self,
        x: torch.Tensor,
        *,
        valid_mask: torch.Tensor | None = None,
        rope_cos_sin: tuple[torch.Tensor, torch.Tensor] | None = None,
        self_attn_mask: torch.Tensor | None = None,
        self_attn_mask_is_invalid: bool = False,
    ) -> torch.Tensor:
        """Apply causal RoPE self-attention on 4D ``(B, L, 4, D_g)`` or 3D ``(B*4, L, D_g)``."""
        if x.ndim == 4:
            b, seq_len, n_g, d_g = x.shape
            if seq_len == 0:
                return x
            q, k, v = (
                self.qkv(x)
                .view(b, seq_len, n_g, 3, self.n_heads, self.head_dim)
                .permute(3, 0, 2, 4, 1, 5)
                .reshape(3, b, n_g * self.n_heads, seq_len, self.head_dim)
            )
            if rope_cos_sin is not None and (
                rope_cos_sin[0].dtype != q.dtype or rope_cos_sin[1].dtype != q.dtype
            ):
                rope_cos_sin = (
                    rope_cos_sin[0].to(q.dtype),
                    rope_cos_sin[1].to(q.dtype),
                )
            q = apply_rope(q, self.inv_freq, rope_cos_sin=rope_cos_sin)
            k = apply_rope(k, self.inv_freq, rope_cos_sin=rope_cos_sin)

            attn_mask = self_attn_mask
            mask_is_inv = bool(self_attn_mask_is_invalid and attn_mask is not None)
            use_is_causal = attn_mask is None and valid_mask is None
            if attn_mask is None and valid_mask is not None:
                pos = torch.arange(seq_len, device=x.device)
                keep = pos[:, None] >= pos[None, :]
                vm = valid_mask.to(torch.bool)
                diag = torch.eye(seq_len, device=x.device, dtype=torch.bool).view(
                    1, 1, seq_len, seq_len
                )
                attn_mask = (
                    keep.view(1, 1, seq_len, seq_len) & vm.view(b, 1, 1, seq_len)
                ) | (diag & (~vm.view(b, 1, seq_len, 1)))
                mask_is_inv = False

            out = models._tpu_or_sdpa_attention(
                q,
                k,
                v,
                attn_mask=attn_mask,
                dropout_p=self.dropout,
                training=self.training,
                is_causal=use_is_causal,
                mask_is_invalid=mask_is_inv,
            )
            merged = (
                out.view(b, n_g, self.n_heads, seq_len, self.head_dim)
                .permute(0, 3, 1, 2, 4)
                .reshape(b, seq_len, n_g, d_g)
            )
            return self.out_drop(self.out_proj(merged))

        b, seq_len, _ = x.shape
        if seq_len == 0:
            return x
        q, k, v = (
            self.qkv(x)
            .view(b, seq_len, 3, self.n_heads, self.head_dim)
            .permute(2, 0, 3, 1, 4)
        )
        if rope_cos_sin is not None and (
            rope_cos_sin[0].dtype != q.dtype or rope_cos_sin[1].dtype != q.dtype
        ):
            rope_cos_sin = (
                rope_cos_sin[0].to(q.dtype),
                rope_cos_sin[1].to(q.dtype),
            )
        q = apply_rope(q, self.inv_freq, rope_cos_sin=rope_cos_sin)
        k = apply_rope(k, self.inv_freq, rope_cos_sin=rope_cos_sin)

        attn_mask = self_attn_mask
        mask_is_inv = bool(self_attn_mask_is_invalid and attn_mask is not None)
        use_is_causal = attn_mask is None and valid_mask is None
        if attn_mask is None and valid_mask is not None:
            pos = torch.arange(seq_len, device=x.device)
            keep = pos[:, None] >= pos[None, :]
            vm = valid_mask.to(torch.bool)
            diag = torch.eye(seq_len, device=x.device, dtype=torch.bool).view(
                1, 1, seq_len, seq_len
            )
            attn_mask = (
                keep.view(1, 1, seq_len, seq_len) & vm.view(b, 1, 1, seq_len)
            ) | (diag & (~vm.view(b, 1, seq_len, 1)))
            mask_is_inv = False

        out = models._tpu_or_sdpa_attention(
            q,
            k,
            v,
            attn_mask=attn_mask,
            dropout_p=self.dropout,
            training=self.training,
            is_causal=use_is_causal,
            mask_is_invalid=mask_is_inv,
        )
        merged = out.transpose(1, 2).contiguous().view(b, seq_len, self.d_model)
        return self.out_drop(self.out_proj(merged))

    def init_static_kv(
        self,
        batch_size: int,
        max_cache_len: int,
        *,
        device: torch.device,
        dtype: torch.dtype,
    ) -> dict[str, torch.Tensor]:
        """Allocate fixed-size circular KV buffers for CUDAGraph-safe causal steps."""
        return sel_common.allocate_static_kv_cache(
            batch_size,
            self.n_heads,
            max_cache_len,
            self.head_dim,
            device=device,
            dtype=dtype,
        )

    def forward_step(
        self,
        x_step: torch.Tensor,
        kv_cache: tuple[torch.Tensor, torch.Tensor]
        | dict[str, torch.Tensor]
        | None = None,
        *,
        pos_idx: int | torch.Tensor,
        max_cache_len: int | None = None,
        rope_cos_sin: tuple[torch.Tensor, torch.Tensor] | None = None,
        slot_idx: torch.Tensor | None = None,
        kv_valid_mask: torch.Tensor | None = None,
    ) -> tuple[
        torch.Tensor, tuple[torch.Tensor, torch.Tensor] | dict[str, torch.Tensor]
    ]:
        """Run exact single-step RoPE causal attention with optional sliding trim."""
        b, seq_len, _ = x_step.shape
        q, k, v = (
            self.qkv(x_step)
            .view(b, seq_len, 3, self.n_heads, self.head_dim)
            .permute(2, 0, 3, 1, 4)
        )
        q = apply_rope_at_pos(q, self.inv_freq, pos_idx, rope_cos_sin=rope_cos_sin)
        k = apply_rope_at_pos(k, self.inv_freq, pos_idx, rope_cos_sin=rope_cos_sin)
        if isinstance(kv_cache, dict):
            out = models.static_kv_step_attention(
                q,
                k,
                v,
                kv_cache,
                pos_idx=pos_idx,
                dropout_p=self.dropout,
                training=self.training,
                slot_idx=slot_idx,
                valid_mask=kv_valid_mask,
            )
            merged = out.transpose(1, 2).contiguous().view(b, seq_len, self.d_model)
            return self.out_drop(self.out_proj(merged)), kv_cache

        if kv_cache is not None:
            k_prev, v_prev = kv_cache
            k = torch.cat((k_prev, k), dim=-2)
            v = torch.cat((v_prev, v), dim=-2)
        if (
            max_cache_len is not None
            and max_cache_len > 0
            and int(k.shape[-2]) > max_cache_len
        ):
            k = k[:, :, -max_cache_len:, :]
            v = v[:, :, -max_cache_len:, :]
        out = models._tpu_or_sdpa_attention(
            q,
            k,
            v,
            attn_mask=None,
            dropout_p=self.dropout,
            training=self.training,
        )
        merged = out.transpose(1, 2).contiguous().view(b, seq_len, self.d_model)
        return self.out_drop(self.out_proj(merged)), (k, v)


__all__ = [
    "Bf16SafeLayerNorm",
    "K4RoPECausalSelfAttention",
    "apply_rope",
    "apply_rope_at_pos",
    "build_rope_cos_sin",
]
