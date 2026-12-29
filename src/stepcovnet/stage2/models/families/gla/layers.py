"""Klein-4 equivariant layers and chunked Gated Linear Attention primitives."""

from __future__ import annotations

import math
from typing import Any

import torch
from torch import nn
from torch.nn import functional as nn_func

from stepcovnet.nn import gla as nn_gla
from stepcovnet.stage2 import constants, weight_int8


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

    @staticmethod
    def _build_fwht_weights(weight: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
        """Transform ``(4, in_c, out_c)`` K4 basis weights to scaled Walsh-Hadamard basis."""
        w0, w1, w2, w3 = weight.to(dtype).unbind(0)
        wp01 = w0 + w1
        wm01 = w0 - w1
        wp23 = w2 + w3
        wm23 = w2 - w3
        return (
            torch.stack((wp01 + wp23, wm01 + wm23, wp01 - wp23, wm01 - wm23), dim=0)
            * 0.25
        )

    @staticmethod
    def _apply_fwht_linear(
        x: torch.Tensor,
        wh_scaled: torch.Tensor,
        bias: torch.Tensor | None,
    ) -> torch.Tensor:
        """Apply exact K4-equivariant linear via Walsh-Hadamard H_4 block diagonalization.

        Uses 4x fewer FLOPs and 4x smaller weight matrix than materializing the
        ``(4 * in_c, 4 * out_c)`` block matrix, while keeping ``state_dict`` and
        equivariance exact (``0.25`` inverse scale folded into ``wh_scaled``).
        """
        orig_shape = x.shape[:-2]
        in_c = int(x.shape[-1])
        out_c = int(wh_scaled.shape[-1])
        x0, x1, x2, x3 = x.reshape(-1, 4, in_c).unbind(dim=1)
        p01 = x0 + x1
        m01 = x0 - x1
        p23 = x2 + x3
        m23 = x2 - x3
        u = torch.stack((p01 + p23, m01 + m23, p01 - p23, m01 - m23), dim=0)
        y0, y1, y2, y3 = torch.bmm(u, wh_scaled).unbind(dim=0)
        qp01 = y0 + y1
        qm01 = y0 - y1
        qp23 = y2 + y3
        qm23 = y2 - y3
        out = torch.stack((qp01 + qp23, qm01 + qm23, qp01 - qp23, qm01 - qm23), dim=1)
        if bias is not None:
            out = out + bias
        return out.reshape(*orig_shape, 4, out_c)

    def _resolve_fwht_params(
        self, dtype: torch.dtype
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Materialize and cache scaled Walsh-Hadamard K4 weights for ``eval()``."""
        key = self._eval_param_key(dtype)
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
        wh_scaled = self._build_fwht_weights(self.weight, dtype).contiguous()
        bias_v = self.bias.to(dtype).contiguous() if self.bias is not None else None
        if can_cache:
            self._eval_cache_key = key
            self._eval_cache_val = (wh_scaled, bias_v)
        return wh_scaled, bias_v

    def _resolve_linear_params(
        self, dtype: torch.dtype
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Materialize transposed equivariant weight and expanded bias for ``dtype``.

        Args:
            dtype: Target parameter dtype matching the incoming activations.

        Returns:
            Tuple ``(w_t, bias_flat)`` ready for ``torch.nn.functional.linear``.
        """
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
        return w_t, bias_flat

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Apply exact K4-equivariant linear transformation to ``(..., 4, in_c)``."""
        orig_shape = x.shape[:-2]
        if self.use_weight_int8 and not self.training and not torch.is_grad_enabled():
            x_flat = x.reshape(*orig_shape, 4 * self.in_channels)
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
            wh_scaled, bias_v = self._eval_cache_val
            if wh_scaled.ndim == 3:
                return self._apply_fwht_linear(x, wh_scaled, bias_v)
            x_flat = x.reshape(*orig_shape, 4 * self.in_channels)
            out = nn_func.linear(x_flat, wh_scaled, bias_v)
            return out.reshape(*orig_shape, 4, self.out_channels)
        if (
            not self.training
            and not torch.is_grad_enabled()
            and not torch.compiler.is_compiling()
        ):
            wh_scaled, bias_v = self._resolve_fwht_params(x.dtype)
            return self._apply_fwht_linear(x, wh_scaled, bias_v)
        wh_scaled = self._build_fwht_weights(self.weight, x.dtype)
        bias_v = self.bias.to(x.dtype) if self.bias is not None else None
        return self._apply_fwht_linear(x, wh_scaled, bias_v)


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


ChunkedGatedLinearAttention = nn_gla.ChunkedGatedLinearAttention
bidirectional_chunked_gla_forward = nn_gla.bidirectional_chunked_gla_forward
_chunked_gla_scan = nn_gla._chunked_gla_scan
