"""Klein-4 equivariant layers and chunked Gated Linear Attention primitives."""

from __future__ import annotations

import contextlib
import math
from typing import Any, cast

import torch
from torch import nn
from torch.nn import functional as nn_func

from stepcovnet.selection import constants, weight_int8


class K4EquivariantLinear(nn.Module):
    """Exact Klein-4 regular-representation equivariant linear layer.

    Maps ``(..., 4, in_channels) -> (..., 4, out_channels)`` using four tied
    basis weight blocks indexed by the Klein-4 Cayley table ``a ^ b`` so that
    ``f(g * x) == g * f(x)`` holds across all ``g in K4``.

    Args:
        in_channels: Per-group-stream input feature width.
        out_channels: Per-group-stream output feature width.
        bias: Include a group-shared bias vector of length ``out_channels``.
    """

    cayley: torch.Tensor

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        *,
        bias: bool = True,
    ) -> None:
        super().__init__()
        self.in_channels = int(in_channels)
        self.out_channels = int(out_channels)
        if self.in_channels < 1 or self.out_channels < 1:
            raise ValueError("in_channels and out_channels must be >= 1")
        self.weight = nn.Parameter(torch.empty(4, self.in_channels, self.out_channels))
        nn.init.kaiming_uniform_(
            self.weight.view(4 * self.in_channels, self.out_channels),
            a=math.sqrt(5),
        )
        self.bias: nn.Parameter | None = (
            nn.Parameter(torch.zeros(self.out_channels)) if bias else None
        )
        cayley = torch.tensor(
            [[a ^ b for b in range(4)] for a in range(4)], dtype=torch.long
        )
        self.register_buffer("cayley", cayley, persistent=False)
        self._eval_cache_key: tuple[Any, ...] | None = None
        self._eval_cache_val: tuple[torch.Tensor, torch.Tensor | None] | None = None
        self.use_weight_int8: bool = False
        self._eval_int8_key: tuple[Any, ...] | None = None
        self._eval_int8_val: (
            tuple[torch.Tensor, torch.Tensor, torch.Tensor | None] | None
        ) = None

    def train(self, mode: bool = True) -> K4EquivariantLinear:
        """Clear materialized eval weights when switching back to train mode."""
        if mode:
            self._eval_cache_key = None
            self._eval_cache_val = None
            self._eval_int8_key = None
            self._eval_int8_val = None
        return super().train(mode)

    def set_weight_int8(
        self, enabled: bool = True, *, dtype: torch.dtype | None = None
    ) -> None:
        """Enable or disable eval-only per-channel INT8 weight packing."""
        self.use_weight_int8 = bool(enabled)
        if not self.use_weight_int8:
            self._eval_int8_key = None
            self._eval_int8_val = None
            return
        self._eval_cache_key = None
        self._eval_cache_val = None
        if not self.training and not torch.is_grad_enabled():
            self._resolve_int8_params(dtype or self.weight.dtype)

    def _eval_param_key(self, dtype: torch.dtype) -> tuple[Any, ...]:
        b_dtype = self.bias.dtype if self.bias is not None else None
        return (
            dtype,
            self.weight.dtype,
            b_dtype,
            self.weight.device,
            int(self.weight._version),
            int(self.bias._version) if self.bias is not None else -1,
        )

    def _resolve_int8_params(
        self, dtype: torch.dtype
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
        """Materialize and cache INT8-packed K4 weights for ``eval()`` inference."""
        key = self._eval_param_key(dtype)
        can_cache = (
            not self.training
            and not torch.is_grad_enabled()
            and not torch.compiler.is_compiling()
        )
        if can_cache and self._eval_int8_key == key and self._eval_int8_val is not None:
            return self._eval_int8_val
        w_t, bias_flat = self._resolve_linear_params(dtype)
        w_int8, scales = weight_int8.quantize_per_channel_int8(w_t, scale_dtype=dtype)
        if can_cache:
            self._eval_int8_key = key
            self._eval_int8_val = (w_int8, scales, bias_flat)
            # Release FP materialized cache so weight-only INT8 saves VRAM.
            self._eval_cache_key = None
            self._eval_cache_val = None
        return w_int8, scales, bias_flat

    def _resolve_linear_params(
        self, dtype: torch.dtype
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Materialize transposed equivariant weight and expanded bias for ``dtype``.

        Args:
            dtype: Target parameter dtype matching the incoming activations.

        Returns:
            Tuple ``(w_t, bias_flat)`` ready for ``torch.nn.functional.linear``.
        """
        w_ver = int(self.weight._version)
        b_ver = int(self.bias._version) if self.bias is not None else -1
        b_dtype = self.bias.dtype if self.bias is not None else None
        key = (dtype, self.weight.dtype, b_dtype, self.weight.device, w_ver, b_ver)
        can_cache = (
            not self.training
            and not torch.is_grad_enabled()
            and not torch.compiler.is_compiling()
        )
        if (
            can_cache
            and self._eval_cache_key == key
            and self._eval_cache_val is not None
        ):
            return self._eval_cache_val
        w_blocks = self.weight[self.cayley]  # (4_a, 4_b, in_c, out_c)
        w_mat = w_blocks.permute(1, 2, 0, 3).reshape(
            4 * self.in_channels, 4 * self.out_channels
        )
        w_t = w_mat.t().to(dtype).contiguous()
        bias_flat = (
            self.bias.unsqueeze(0)
            .expand(4, self.out_channels)
            .reshape(-1)
            .to(dtype)
            .contiguous()
            if self.bias is not None
            else None
        )
        if can_cache:
            self._eval_cache_key = key
            self._eval_cache_val = (w_t, bias_flat)
        return w_t, bias_flat

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Apply exact K4-equivariant linear transformation to ``(..., 4, in_c)``."""
        orig_shape = x.shape[:-2]
        x_flat = x.reshape(*orig_shape, 4 * self.in_channels)
        if self.use_weight_int8 and not self.training and not torch.is_grad_enabled():
            if (torch.compiler.is_compiling() and self._eval_int8_val is not None) or (
                not torch.compiler.is_compiling()
                and self._eval_int8_val is not None
                and self._eval_int8_key == self._eval_param_key(x.dtype)
            ):
                w_int8, scales, bias_flat = self._eval_int8_val
            else:
                w_int8, scales, bias_flat = self._resolve_int8_params(x.dtype)
            out = weight_int8.int8_weight_linear(x_flat, w_int8, scales, bias_flat)
            return out.reshape(*orig_shape, 4, self.out_channels)

        if (
            not self.training
            and not torch.is_grad_enabled()
            and self._eval_cache_val is not None
            and (
                (
                    torch.compiler.is_compiling()
                    and self._eval_cache_key is not None
                    and self._eval_cache_key[0] == x.dtype
                )
                or (
                    not torch.compiler.is_compiling()
                    and self._eval_cache_key == self._eval_param_key(x.dtype)
                )
            )
        ):
            w_t, bias_flat = self._eval_cache_val
            out = nn_func.linear(x_flat, w_t, bias_flat)
        elif (
            not self.training
            and not torch.is_grad_enabled()
            and not torch.compiler.is_compiling()
        ):
            w_t, bias_flat = self._resolve_linear_params(x.dtype)
            out = nn_func.linear(x_flat, w_t, bias_flat)
        else:
            # Build equivariant block matrix via unbind + cat (no gather/scatter_add
            # or .t().contiguous() overhead in compiled/XLA backward).
            w0, w1, w2, w3 = self.weight.to(x.dtype).unbind(0)
            w_mat = torch.cat(
                (
                    torch.cat((w0, w1, w2, w3), dim=1),
                    torch.cat((w1, w0, w3, w2), dim=1),
                    torch.cat((w2, w3, w0, w1), dim=1),
                    torch.cat((w3, w2, w1, w0), dim=1),
                ),
                dim=0,
            )
            out = torch.matmul(x_flat, w_mat)
            if self.bias is not None:
                bias_flat = (
                    self.bias.unsqueeze(0)
                    .expand(4, self.out_channels)
                    .reshape(-1)
                    .to(x.dtype)
                )
                out = out + bias_flat
        return out.reshape(*orig_shape, 4, self.out_channels)


class K4EquivariantHead(nn.Module):
    """Exact Klein-4 equivariant 256-class output head via orbit tying.

    Partitions the 256 arrow classes into 100 Klein-4 orbits and applies exact
    stabilizer averaging so self-symmetric classes (e.g., blank, ``L+R``,
    ``D+U``) remain strictly invariant under their stabilizing subgroup while
    all classes transform equivariantly across ``m in {0, 1, 2, 3}``.

    Accepts either 4-stream representations ``(..., 4, hidden_channels)`` (exact
    $K_4$ equivariance) or flattened representations ``(..., in_dim)`` when
    adapted to a standard scalar-width decoder hidden vector.

    Args:
        hidden_channels: Per-group-stream width ``D_g``.
        in_dim: Optional decoder hidden dimension when feeding ungrouped
            ``(..., in_dim)`` tensors directly; if ``None``, accepts
            ``(..., 4, hidden_channels)`` or ``(..., 4 * hidden_channels)``.
        bias: Include per-orbit shared bias parameters.
    """

    cls_to_orbit: torch.Tensor
    stab_mix: torch.Tensor

    def __init__(
        self,
        hidden_channels: int,
        *,
        in_dim: int | None = None,
        bias: bool = True,
    ) -> None:
        super().__init__()
        self.hidden_channels = int(hidden_channels)
        if self.hidden_channels < 1:
            raise ValueError(f"hidden_channels must be >= 1, got {hidden_channels}")
        self.in_dim = int(in_dim) if in_dim is not None else None
        self.in_proj: nn.Linear | None = None
        if self.in_dim is not None and self.in_dim != 4 * self.hidden_channels:
            in_proj = nn.Linear(self.in_dim, 4 * self.hidden_channels)
            nn.init.normal_(in_proj.weight, std=0.02)
            nn.init.zeros_(in_proj.bias)
            self.in_proj = in_proj

        orbits: list[int] = []
        orbit_id_of_canon: dict[int, int] = {}
        cls_to_orbit = torch.zeros(constants.N_ARROW_CLASSES, dtype=torch.long)
        stab_mix = torch.zeros(constants.N_ARROW_CLASSES, 4, 4, dtype=torch.float32)

        for c in range(constants.N_ARROW_CLASSES):
            canon = min(int(constants.MIRROR_TABLES[m, c]) for m in range(4))
            if canon not in orbit_id_of_canon:
                orbit_id_of_canon[canon] = len(orbits)
                orbits.append(canon)
            cls_to_orbit[c] = orbit_id_of_canon[canon]
            stab = [g for g in range(4) if int(constants.MIRROR_TABLES[g, canon]) == c]
            inv_s = 1.0 / float(len(stab))
            for g in stab:
                for h in range(4):
                    stab_mix[c, g ^ h, h] += inv_s

        self.n_orbits = len(orbits)
        self.register_buffer("cls_to_orbit", cls_to_orbit, persistent=False)
        self.register_buffer("stab_mix", stab_mix, persistent=False)
        self.orbit_weight = nn.Parameter(
            torch.empty(self.n_orbits, 4, self.hidden_channels)
        )
        nn.init.normal_(self.orbit_weight, std=0.02)
        self.orbit_bias: nn.Parameter | None = (
            nn.Parameter(torch.zeros(self.n_orbits)) if bias else None
        )
        self._eval_head_key: tuple[Any, ...] | None = None
        self._eval_head_val: tuple[torch.Tensor, torch.Tensor | None] | None = None

    def train(self, mode: bool = True) -> K4EquivariantHead:
        """Clear materialized eval head weights when switching back to train mode."""
        if mode:
            self._eval_head_key = None
            self._eval_head_val = None
        return super().train(mode)

    def _resolve_head_params(
        self, dtype: torch.dtype
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Materialize 256-class orbit-tied weight matrix and bias for ``dtype``.

        Args:
            dtype: Target parameter dtype matching projected hidden states.

        Returns:
            Tuple ``(w_flat, b_cls)`` ready for ``torch.nn.functional.linear``.
        """
        w_ver = int(self.orbit_weight._version)
        b_ver = int(self.orbit_bias._version) if self.orbit_bias is not None else -1
        b_dtype = self.orbit_bias.dtype if self.orbit_bias is not None else None
        key = (
            dtype,
            self.orbit_weight.dtype,
            b_dtype,
            self.orbit_weight.device,
            w_ver,
            b_ver,
        )
        can_cache = (
            not self.training
            and not torch.is_grad_enabled()
            and not torch.compiler.is_compiling()
        )
        if can_cache and self._eval_head_key == key and self._eval_head_val is not None:
            return self._eval_head_val
        w_gathered = self.orbit_weight[self.cls_to_orbit]  # (256, 4, D_g)
        w_cls = torch.bmm(self.stab_mix.to(w_gathered.dtype), w_gathered)
        w_flat = (
            w_cls.reshape(constants.N_ARROW_CLASSES, 4 * self.hidden_channels)
            .to(dtype)
            .contiguous()
        )
        b_cls = (
            self.orbit_bias[self.cls_to_orbit].to(dtype).contiguous()
            if self.orbit_bias is not None
            else None
        )
        if can_cache:
            self._eval_head_key = key
            self._eval_head_val = (w_flat, b_cls)
        return w_flat, b_cls

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Project ``(..., 4, D_g)`` or ``(..., in_dim)`` to ``(..., 256)`` float32 logits."""
        if x.ndim >= 2 and x.shape[-2] == 4 and x.shape[-1] == self.hidden_channels:
            z_flat = x.reshape(*x.shape[:-2], 4 * self.hidden_channels)
        elif self.in_proj is not None and x.shape[-1] == self.in_dim:
            z_flat = self.in_proj(x)
        elif x.shape[-1] == 4 * self.hidden_channels:
            z_flat = x
        else:
            raise ValueError(
                f"Expected shape (..., 4, {self.hidden_channels}), "
                f"(..., {4 * self.hidden_channels}), or in_dim={self.in_dim}, "
                f"got {tuple(x.shape)}"
            )

        b_dtype = self.orbit_bias.dtype if self.orbit_bias is not None else None
        if (
            not self.training
            and not torch.is_grad_enabled()
            and self._eval_head_val is not None
            and (
                (
                    torch.compiler.is_compiling()
                    and self._eval_head_key is not None
                    and self._eval_head_key[0] == z_flat.dtype
                )
                or (
                    not torch.compiler.is_compiling()
                    and self._eval_head_key
                    == (
                        z_flat.dtype,
                        self.orbit_weight.dtype,
                        b_dtype,
                        self.orbit_weight.device,
                        int(self.orbit_weight._version),
                        int(self.orbit_bias._version)
                        if self.orbit_bias is not None
                        else -1,
                    )
                )
            )
        ):
            w_flat, b_cls = self._eval_head_val
        else:
            w_flat, b_cls = self._resolve_head_params(z_flat.dtype)
        return nn_func.linear(z_flat, w_flat, b_cls).float()


class K4EquivariantPanelRollHead(nn.Module):
    """Exact Klein-4 equivariant per-panel binary roll head for 4-stream models.

    Maps 4-orientation regular-representation hidden states ``(..., 4, D_g)``
    into per-panel logits ``(..., 4)`` ordered ``(L, D, U, R)`` using exact
    stabilizer averaging over the two Klein-4 panel orbits:
    ``{L, R}`` (stabilized by ``D<->U``) and ``{D, U}`` (stabilized by ``L<->R``).
    """

    def __init__(self, hidden_channels: int) -> None:
        super().__init__()
        d = int(hidden_channels)
        if d < 1:
            raise ValueError(f"hidden_channels must be >= 1, got {hidden_channels}")
        self.hidden_channels = d
        self.horiz_mlp = nn.Sequential(
            nn.Linear(2 * d, d),
            nn.GELU(),
            nn.Linear(d, 1),
        )
        self.vert_mlp = nn.Sequential(
            nn.Linear(2 * d, d),
            nn.GELU(),
            nn.Linear(d, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Project ``(..., 4, D_g)`` to ``(..., 4)`` float32 per-panel roll logits."""
        if x.ndim < 2 or x.shape[-2] != 4 or x.shape[-1] != self.hidden_channels:
            raise ValueError(
                f"Expected shape (..., 4, {self.hidden_channels}), got {tuple(x.shape)}"
            )
        hf = x.float()
        s0, s1, s2, s3 = hf[..., 0, :], hf[..., 1, :], hf[..., 2, :], hf[..., 3, :]
        h_l = 0.5 * (s0 + s2)
        h_r = 0.5 * (s1 + s3)
        h_d = 0.5 * (s0 + s1)
        h_u = 0.5 * (s2 + s3)
        logit_l = self.horiz_mlp(torch.cat([h_l, h_r], dim=-1))
        logit_r = self.horiz_mlp(torch.cat([h_r, h_l], dim=-1))
        logit_d = self.vert_mlp(torch.cat([h_d, h_u], dim=-1))
        logit_u = self.vert_mlp(torch.cat([h_u, h_d], dim=-1))
        return torch.cat([logit_l, logit_d, logit_u, logit_r], dim=-1)


class ChunkedGatedLinearAttention(nn.Module):
    """Pure-PyTorch Chunked Gated Linear Attention (Yang et al., ICML 2024).

    Strictly causal multi-head linear attention with data-dependent diagonal
    decay ``exp(logsigmoid(g_proj(x)))``. Uses midpoint-anchored ``2D`` chunk
    matmuls for intra-chunk dependencies and ``float32`` recurrent state scans
    across chunks (max tensor rank ``5``, zero ``einsum``/``scatter_add``).

    Args:
        d_model: Model hidden width.
        n_heads: Number of attention heads (must divide ``d_model``).
        chunk_size: Sequence chunk length for parallel intra-chunk matmuls.
        dropout: Output projection dropout probability.
    """

    def __init__(
        self,
        d_model: int = 256,
        n_heads: int = 8,
        chunk_size: int = 16,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        self.d_model = int(d_model)
        self.n_heads = int(n_heads)
        self.chunk_size = max(1, int(chunk_size))
        if self.d_model % self.n_heads != 0:
            raise ValueError(
                f"d_model={self.d_model} must be divisible by n_heads={self.n_heads}"
            )
        self.head_dim = self.d_model // self.n_heads

        self.q_proj = nn.Linear(self.d_model, self.d_model, bias=False)
        self.k_proj = nn.Linear(self.d_model, self.d_model, bias=False)
        self.v_proj = nn.Linear(self.d_model, self.d_model, bias=False)
        self.g_proj = nn.Linear(self.d_model, self.d_model, bias=True)
        # sigmoid(2.0) ~ 0.88 retention per step for multi-phrase memory.
        nn.init.constant_(self.g_proj.bias, 2.0)
        self.out_gate = nn.Linear(self.d_model, self.d_model, bias=False)
        self.group_norm = nn.LayerNorm(self.head_dim)
        self.out_proj = nn.Linear(self.d_model, self.d_model, bias=False)
        self.out_drop = nn.Dropout(float(dropout))
        # Cached causal lower-triangular mask avoids per-layer/per-step GPU allocs.
        tril_mask = torch.tril(
            torch.ones((self.chunk_size, self.chunk_size), dtype=torch.bool)
        ).view(1, 1, 1, self.chunk_size, self.chunk_size)
        self.register_buffer("_tril_mask", tril_mask, persistent=False)
        self._eval_qkv_key: tuple[Any, ...] | None = None
        self._eval_qkv_w: torch.Tensor | None = None

    def train(self, mode: bool = True) -> ChunkedGatedLinearAttention:
        """Clear cached QKV weights when switching back to train mode."""
        if mode:
            self._eval_qkv_key = None
            self._eval_qkv_w = None
        return super().train(mode)

    @staticmethod
    def _resolve_scan_mode(x: torch.Tensor) -> tuple[str, bool, torch.dtype]:
        dev_type = (
            x.device.type if x.device.type in ("cuda", "cpu", "tpu", "xla") else "cpu"
        )
        ac_enabled = torch.is_autocast_enabled(dev_type)
        ac_dtype = torch.get_autocast_dtype(dev_type) if ac_enabled else x.dtype
        is_fp16 = bool(
            (ac_enabled and ac_dtype == torch.float16)
            or (not ac_enabled and x.dtype == torch.float16)
        )
        is_bf16 = bool(
            (not is_fp16)
            and (
                (ac_enabled and ac_dtype == torch.bfloat16)
                or (not ac_enabled and x.dtype == torch.bfloat16)
            )
        )
        compute_dtype = torch.bfloat16 if is_bf16 else torch.float32
        return dev_type, is_fp16, compute_dtype

    def _prep(
        self,
        x: torch.Tensor,
        *,
        valid_mask: torch.Tensor | None = None,
        qkv_dtype: torch.dtype = torch.float32,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        b, seq_len, _ = x.shape
        can_cache = (
            not self.training
            and not torch.is_grad_enabled()
            and not torch.compiler.is_compiling()
        )
        if can_cache:
            qkv_key = (
                x.dtype,
                self.q_proj.weight.dtype,
                self.k_proj.weight.dtype,
                self.v_proj.weight.dtype,
                self.q_proj.weight.device,
                int(self.q_proj.weight._version),
                int(self.k_proj.weight._version),
                int(self.v_proj.weight._version),
            )
            if self._eval_qkv_w is not None and self._eval_qkv_key == qkv_key:
                qkv_w = self._eval_qkv_w
            else:
                qkv_w = torch.cat(
                    (self.q_proj.weight, self.k_proj.weight, self.v_proj.weight), dim=0
                ).to(x.dtype)
                self._eval_qkv_key = qkv_key
                self._eval_qkv_w = qkv_w
        else:
            qkv_w = torch.cat(
                (self.q_proj.weight, self.k_proj.weight, self.v_proj.weight), dim=0
            ).to(x.dtype)
        q, k, v = (
            nn_func.linear(x, qkv_w)
            .view(b, seq_len, 3, self.n_heads, self.head_dim)
            .permute(2, 0, 3, 1, 4)
        )
        log_a = (
            nn_func.logsigmoid(self.g_proj(x).float())
            .view(b, seq_len, self.n_heads, self.head_dim)
            .transpose(1, 2)
        )
        scale = float(self.head_dim) ** -0.5
        q = (
            (q.to(qkv_dtype) * scale)
            if qkv_dtype == torch.bfloat16
            else (q.float() * scale)
        )
        k = k.to(qkv_dtype)
        v = v.to(qkv_dtype)
        if valid_mask is not None:
            vm = valid_mask.to(torch.bool).view(b, 1, seq_len, 1)
            k = k.masked_fill(~vm, 0.0)
            v = v.masked_fill(~vm, 0.0)
            log_a = log_a.masked_fill(~vm, 0.0)
        return q, k, v, log_a

    def _finish_output(self, o: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
        b, seq_len, _ = x.shape
        # Compute LayerNorm stats in fp32 so large unnormalized GLA states do
        # not overflow fp16 variance (x^2 > 65504) before normalizing.
        w = (
            self.group_norm.weight.float()
            if self.group_norm.weight is not None
            else None
        )
        bias = (
            self.group_norm.bias.float() if self.group_norm.bias is not None else None
        )
        with torch.amp.autocast(device_type=x.device.type, enabled=False):
            o_norm = nn_func.layer_norm(
                o.float(),
                self.group_norm.normalized_shape,
                w,
                bias,
                self.group_norm.eps,
            )
        o_cast = o_norm.to(x.dtype)
        o_flat = o_cast.transpose(1, 2).reshape(b, seq_len, self.d_model)
        gated = o_flat * torch.sigmoid(self.out_gate(x))
        return self.out_drop(self.out_proj(gated))

    def forward_recurrent(
        self,
        x: torch.Tensor,
        *,
        valid_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Exact step-by-step ``O(L)`` recurrent pass for parity verification."""
        b, seq_len, _ = x.shape
        dev_type, is_fp16, compute_dtype = self._resolve_scan_mode(x)
        q, k, v, log_a = self._prep(x, valid_mask=valid_mask, qkv_dtype=compute_dtype)
        # Keep fp16 autocast off for kv/exp, while accumulating bf16/fp32 state in fp32.
        scan_cm = (
            torch.amp.autocast(device_type=dev_type, enabled=False)
            if is_fp16
            else contextlib.nullcontext()
        )
        with scan_cm:
            state = q.new_zeros(
                b, self.n_heads, self.head_dim, self.head_dim, dtype=torch.float32
            )
            outs: list[torch.Tensor] = []
            for t in range(seq_len):
                a_t = torch.exp(log_a[:, :, t, :])
                kv_t = torch.matmul(
                    k[:, :, t, :].unsqueeze(-1), v[:, :, t, :].unsqueeze(-2)
                ).float()
                with torch.amp.autocast(device_type=dev_type, enabled=False):
                    state = state * a_t.unsqueeze(-1) + kv_t
                    o_t = torch.matmul(
                        q[:, :, t, :].float().unsqueeze(-2), state
                    ).squeeze(-2)
                outs.append(o_t)
            o = torch.stack(outs, dim=2)
        return self._finish_output(o, x)

    def init_static_state(
        self, batch_size: int, *, device: torch.device
    ) -> dict[str, torch.Tensor]:
        """Allocate pre-sized GLA recurrent matrix buffer for static-step decoding."""
        return {
            "state": torch.zeros(
                (batch_size, self.n_heads, self.head_dim, self.head_dim),
                device=device,
                dtype=torch.float32,
            )
        }

    def forward_step(
        self,
        x_step: torch.Tensor,
        state: torch.Tensor | dict[str, torch.Tensor] | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | dict[str, torch.Tensor]]:
        """Run exact single-step ``O(1)`` GLA recurrence for free-run decoding."""
        b = int(x_step.shape[0])
        dev_type, is_fp16, compute_dtype = self._resolve_scan_mode(x_step)
        q, k, v, log_a = self._prep(x_step, valid_mask=None, qkv_dtype=compute_dtype)
        if isinstance(state, dict):
            static_buf: torch.Tensor | None = state["state"]
            cur_state = static_buf
        else:
            static_buf = None
            cur_state = (
                q.new_zeros(
                    b,
                    self.n_heads,
                    self.head_dim,
                    self.head_dim,
                    dtype=torch.float32,
                )
                if state is None
                else state.float()
            )
        scan_cm = (
            torch.amp.autocast(device_type=dev_type, enabled=False)
            if is_fp16
            else contextlib.nullcontext()
        )
        with scan_cm:
            a_t = torch.exp(log_a[:, :, 0, :])
            kv_t = torch.matmul(
                k[:, :, 0, :].unsqueeze(-1), v[:, :, 0, :].unsqueeze(-2)
            ).float()
            with torch.amp.autocast(device_type=dev_type, enabled=False):
                next_state = cur_state * a_t.unsqueeze(-1) + kv_t
                o_t = torch.matmul(
                    q[:, :, 0, :].float().unsqueeze(-2), next_state
                ).squeeze(-2)
            o = o_t.unsqueeze(2)
        out = self._finish_output(o, x_step)
        if static_buf is not None:
            static_buf.copy_(next_state)
            return out, state  # type: ignore[return-value]
        return out, next_state

    def forward(
        self,
        x: torch.Tensor,
        *,
        valid_mask: torch.Tensor | None = None,
        inter_tril: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Run chunked parallel intra-chunk + inter-chunk GLA forward."""
        _, seq_len, _ = x.shape
        if seq_len == 0:
            return x
        dev_type, is_fp16, compute_dtype = self._resolve_scan_mode(x)
        q, k, v, log_a = self._prep(x, valid_mask=valid_mask, qkv_dtype=compute_dtype)
        o = _chunked_gla_scan(
            q,
            k,
            v,
            log_a,
            seq_len=seq_len,
            chunk_size=self.chunk_size,
            n_heads=self.n_heads,
            head_dim=self.head_dim,
            tril_mask=cast(torch.Tensor, self._tril_mask),
            dev_type=dev_type,
            is_fp16=is_fp16,
            compute_dtype=compute_dtype,
            inter_tril=inter_tril,
        )
        return self._finish_output(o, x)


def _chunked_gla_scan(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    log_a: torch.Tensor,
    *,
    seq_len: int,
    chunk_size: int,
    n_heads: int,
    head_dim: int,
    tril_mask: torch.Tensor,
    dev_type: str,
    is_fp16: bool,
    compute_dtype: torch.dtype,
    inter_tril: torch.Tensor | None = None,
) -> torch.Tensor:
    """Run midpoint-anchored chunked parallel GLA scan on ``(B, H_eff, L, D_h)``."""
    b = int(q.shape[0])
    c = int(chunk_size)
    pad = (c - (seq_len % c)) % c
    # Disable autocast only for fp16 (to prevent exp(±30) overflow), allowing native
    # bf16 tensor-core intra-chunk matmuls while keeping inter-chunk state scan in fp32.
    intra_cm = (
        torch.amp.autocast(device_type=dev_type, enabled=False)
        if is_fp16
        else contextlib.nullcontext()
    )
    with intra_cm:
        if pad > 0:
            q = nn_func.pad(q, (0, 0, 0, pad))
            k = nn_func.pad(k, (0, 0, 0, pad))
            v = nn_func.pad(v, (0, 0, 0, pad))
            log_a = nn_func.pad(log_a, (0, 0, 0, pad))

        n_chunks = q.shape[2] // c
        qc = q.view(b, n_heads, n_chunks, c, head_dim)
        kc = k.view(b, n_heads, n_chunks, c, head_dim)
        vc = v.view(b, n_heads, n_chunks, c, head_dim)
        lac = log_a.view(b, n_heads, n_chunks, c, head_dim)

        # Midpoint-anchored exp(±30) q_scaled @ k_scaled stays fp32 so 7-bit bf16
        # mantissas never suffer ±exp(16) cancellation; bounded-decay matmuls
        # (o_intra, kv_chunk) use native bf16 tensor cores when outer autocast is bf16.
        with torch.amp.autocast(device_type=dev_type, enabled=False):
            qc_f = qc.float()
            kc_f = kc.float()
            g_cum = torch.cumsum(lac, dim=3)
            g_mid = g_cum[:, :, :, c // 2 : c // 2 + 1, :].detach()
            q_scaled = qc_f * torch.exp((g_cum - g_mid).clamp(-30.0, 30.0))
            k_scaled = kc_f * torch.exp((g_mid - g_cum).clamp(-30.0, 30.0))
            attn_intra = torch.matmul(q_scaled, k_scaled.transpose(-2, -1))
            attn_intra = attn_intra.masked_fill(~tril_mask, 0.0)
            g_end = g_cum[:, :, :, -1, :]
            k_decay = kc_f * torch.exp((g_end.unsqueeze(3) - g_cum).clamp(min=-60.0))
            q_decay_f = qc_f * torch.exp(g_cum.clamp(min=-60.0))

        o_intra = torch.matmul(attn_intra.to(compute_dtype), vc)
        kv_chunk = torch.matmul(k_decay.to(compute_dtype).transpose(-2, -1), vc)

    with torch.amp.autocast(device_type=dev_type, enabled=False):
        # Parallel 1-matmul inter-chunk state scan (max tensor rank 5, zero loops):
        # state_t = sum_{j < t} exp(sum_{m=j+1}^{t-1} g_end_m) * kv_j
        log_d = torch.cumsum(g_end.clamp(min=-60.0), dim=2)
        log_d_k = log_d.permute(0, 1, 3, 2)
        log_d_prev = nn_func.pad(log_d_k[:, :, :, :-1], (1, 0))
        diff = log_d_prev.unsqueeze(-1) - log_d_k.unsqueeze(-2)
        inter_mask = (
            inter_tril
            if inter_tril is not None
            else torch.tril(
                torch.ones((n_chunks, n_chunks), device=q.device, dtype=torch.bool),
                diagonal=-1,
            )
        )
        decay_mat = torch.where(
            inter_mask, torch.exp(diff.clamp(min=-60.0, max=0.0)), 0.0
        )
        kv_p = kv_chunk.float().permute(0, 1, 3, 2, 4)
        if compute_dtype == torch.bfloat16:
            states_c = torch.matmul(
                decay_mat.to(compute_dtype), kv_p.to(compute_dtype)
            ).permute(0, 1, 3, 2, 4)
            o_inter = torch.matmul(q_decay_f.to(compute_dtype), states_c).float()
        else:
            states = (
                torch.matmul(decay_mat.to(compute_dtype), kv_p.to(compute_dtype))
                .float()
                .permute(0, 1, 3, 2, 4)
            )
            o_inter = torch.matmul(q_decay_f, states)
        return (o_intra.float() + o_inter).reshape(b, n_heads, n_chunks * c, head_dim)[
            :, :, :seq_len, :
        ]


def bidirectional_chunked_gla_forward(
    gla_fwd: ChunkedGatedLinearAttention,
    gla_bwd: ChunkedGatedLinearAttention,
    x: torch.Tensor,
    *,
    valid_mask: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Run paired forward/reverse GLA scans packed into one ``2 * H`` scan.

    Preserves exact per-direction weights and LayerNorm/output projections while
    halving chunked GLA scan kernel/XLA op launches compared to invoking
    ``gla_fwd`` and ``gla_bwd`` separately.

    Args:
        gla_fwd: Forward-direction :class:`ChunkedGatedLinearAttention`.
        gla_bwd: Reverse-direction :class:`ChunkedGatedLinearAttention`.
        x: Input sequence ``(B, L, D)``.
        valid_mask: Optional boolean mask ``(B, L)``.

    Returns:
        Tuple ``(fwd_out, bwd_out)`` both in forward sequence order ``(B, L, D)``.
    """
    _, seq_len, _ = x.shape
    if seq_len == 0:
        return x, x
    bwd_in = torch.flip(x, dims=[1])
    m_rev = torch.flip(valid_mask, dims=[1]) if valid_mask is not None else None
    if (
        gla_fwd.chunk_size != gla_bwd.chunk_size
        or gla_fwd.n_heads != gla_bwd.n_heads
        or gla_fwd.head_dim != gla_bwd.head_dim
    ):
        return (
            gla_fwd(x, valid_mask=valid_mask),
            torch.flip(gla_bwd(bwd_in, valid_mask=m_rev), dims=[1]),
        )

    dev_type, is_fp16, compute_dtype = gla_fwd._resolve_scan_mode(x)
    qf, kf, vf, la_f = gla_fwd._prep(x, valid_mask=valid_mask, qkv_dtype=compute_dtype)
    qb, kb, vb, la_b = gla_bwd._prep(bwd_in, valid_mask=m_rev, qkv_dtype=compute_dtype)
    o_pack = _chunked_gla_scan(
        torch.cat([qf, qb], dim=1),
        torch.cat([kf, kb], dim=1),
        torch.cat([vf, vb], dim=1),
        torch.cat([la_f, la_b], dim=1),
        seq_len=seq_len,
        chunk_size=gla_fwd.chunk_size,
        n_heads=2 * gla_fwd.n_heads,
        head_dim=gla_fwd.head_dim,
        tril_mask=cast(torch.Tensor, gla_fwd._tril_mask),
        dev_type=dev_type,
        is_fp16=is_fp16,
        compute_dtype=compute_dtype,
    )
    o_f, o_b = o_pack.split(gla_fwd.n_heads, dim=1)
    fwd_out = gla_fwd._finish_output(o_f, x)
    bwd_out = torch.flip(gla_bwd._finish_output(o_b, bwd_in), dims=[1])
    return fwd_out, bwd_out
