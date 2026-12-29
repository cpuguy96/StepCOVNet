"""Sliding-window local causal attention, K4 perm tables, and hybrid GLA blocks."""

from __future__ import annotations

from typing import Any

import torch
from torch import nn
from torch.nn import functional as nn_func

from stepcovnet import runtime
from stepcovnet.nn import deltanet
from stepcovnet.nn import transformer as itgpt_tx
from stepcovnet.stage2 import constants, models
from stepcovnet.stage2.models import common as sel_common
from stepcovnet.stage2.models.families.gla import layers


class _LocalCausalAttention(nn.Module):
    """Sliding-window causal multi-head self-attention."""

    _win_mask: torch.Tensor
    _win_self_mask: torch.Tensor

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        *,
        window_size: int = 32,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        self.d_model = int(d_model)
        self.n_heads = int(n_heads)
        self.window_size = max(1, int(window_size))
        if self.d_model % self.n_heads != 0:
            raise ValueError(
                f"d_model={self.d_model} must be divisible by n_heads={self.n_heads}"
            )
        self.head_dim = self.d_model // self.n_heads
        self.dropout = float(dropout)
        self.qkv = nn.Linear(self.d_model, 3 * self.d_model, bias=False)
        self.out_proj = nn.Linear(self.d_model, self.d_model, bias=False)
        self.out_drop = nn.Dropout(self.dropout)
        w = self.window_size
        qi = torch.arange(w)[:, None]
        kj = torch.arange(2 * w)[None, :]
        diff = w + qi - kj
        self.register_buffer(
            "_win_mask",
            ((diff >= 0) & (diff < w)).view(1, 1, 1, w, 2 * w),
            persistent=False,
        )
        self.register_buffer(
            "_win_self_mask",
            (diff == 0).view(1, 1, 1, w, 2 * w),
            persistent=False,
        )

    def forward(
        self,
        x: torch.Tensor,
        *,
        valid_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        b, seq_len, _ = x.shape
        if seq_len == 0:
            return x
        q, k, v = (
            self.qkv(x)
            .view(b, seq_len, 3, self.n_heads, self.head_dim)
            .permute(2, 0, 1, 3, 4)
        )
        w = self.window_size
        if seq_len > 2 * w:
            on_tpu = runtime.is_tpu_device(x.device)
            # On TPU v5e-1 (128x128 MXU), tile queries at 128 when seq_len >= 128
            # and w <= 64 to cut padded FLOPs ~4x and K/V unfold overlap by 37.5%.
            blk = 128 if (on_tpu and seq_len >= 128 and w <= 64) else w
            kw_len = blk + w
            pad_r = (blk - (seq_len % blk)) % blk
            padded_len = seq_len + pad_r
            n_chunks = padded_len // blk
            q_pad = nn_func.pad(q, (0, 0, 0, 0, 0, pad_r)) if pad_r > 0 else q
            q_4d = q_pad.reshape(
                b * n_chunks, blk, self.n_heads, self.head_dim
            ).transpose(1, 2)
            k_4d = (
                nn_func.pad(k, (0, 0, 0, 0, w, pad_r))
                .unfold(1, kw_len, blk)
                .permute(0, 1, 2, 4, 3)
                .reshape(b * n_chunks, self.n_heads, kw_len, self.head_dim)
            )
            v_4d = (
                nn_func.pad(v, (0, 0, 0, 0, w, pad_r))
                .unfold(1, kw_len, blk)
                .permute(0, 1, 2, 4, 3)
                .reshape(b * n_chunks, self.n_heads, kw_len, self.head_dim)
            )
            if blk == w:
                win_mask = self._win_mask
                win_self_mask = self._win_self_mask
            else:
                qi = torch.arange(blk, device=x.device)[:, None]
                kj = torch.arange(kw_len, device=x.device)[None, :]
                diff_blk = w + qi - kj
                win_mask = ((diff_blk >= 0) & (diff_blk < w)).view(1, 1, 1, blk, kw_len)
                win_self_mask = (diff_blk == 0).view(1, 1, 1, blk, kw_len)
            key_pos = (torch.arange(n_chunks, device=x.device) * blk)[
                :, None
            ] + torch.arange(kw_len, device=x.device)[None, :]
            key_in_bounds = ((key_pos >= w) & (key_pos < (w + seq_len))).view(
                1, n_chunks, 1, 1, kw_len
            )
            mask_c = win_mask & key_in_bounds
            if valid_mask is not None:
                vm_pad = nn_func.pad(valid_mask.to(torch.bool), (w, pad_r), value=False)
                vm_k = vm_pad.unfold(1, kw_len, blk).view(b, n_chunks, 1, 1, kw_len)
                vm_q = vm_pad[:, w:].view(b, n_chunks, 1, blk, 1)
                mask_c = (mask_c & vm_k) | (win_self_mask & (~vm_q))
            elif pad_r > 0:
                q_in_bounds = (
                    torch.arange(padded_len, device=x.device) < seq_len
                ).view(1, n_chunks, 1, blk, 1)
                mask_c = mask_c | (win_self_mask & (~q_in_bounds))
            mask_4d = mask_c.expand(b, n_chunks, 1, blk, kw_len).reshape(
                b * n_chunks, 1, blk, kw_len
            )
            out_4d = models._tpu_or_sdpa_attention(
                q_4d,
                k_4d,
                v_4d,
                attn_mask=mask_4d,
                dropout_p=self.dropout,
                training=self.training,
            )
            out_flat = out_4d.transpose(1, 2).reshape(b, padded_len, self.d_model)
            if pad_r > 0:
                out_flat = out_flat[:, :seq_len, :]
        else:
            idx = torch.arange(seq_len, device=x.device)
            diff = idx[:, None] - idx[None, :]
            keep = (diff >= 0) & (diff < w)
            if valid_mask is not None:
                vm = valid_mask.to(torch.bool)
                diag = torch.eye(seq_len, device=x.device, dtype=torch.bool).view(
                    1, 1, seq_len, seq_len
                )
                # Ensure padded query rows keep self-attention slot so softmax never NaNs.
                attn_mask = (
                    keep.view(1, 1, seq_len, seq_len) & vm.view(b, 1, 1, seq_len)
                ) | (diag & (~vm.view(b, 1, seq_len, 1)))
            else:
                attn_mask = keep
            out = models._tpu_or_sdpa_attention(
                q.transpose(1, 2),
                k.transpose(1, 2),
                v.transpose(1, 2),
                attn_mask=attn_mask,
                dropout_p=self.dropout,
                training=self.training,
            )
            out_flat = out.transpose(1, 2).reshape(b, seq_len, self.d_model)
        return self.out_drop(self.out_proj(out_flat))

    def init_static_kv(
        self,
        batch_size: int,
        *,
        device: torch.device,
        dtype: torch.dtype,
    ) -> dict[str, torch.Tensor]:
        """Allocate circular sliding-window KV buffers for static-step decoding."""
        return sel_common.allocate_static_kv_cache(
            batch_size,
            self.n_heads,
            self.window_size,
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
        pos_idx: int | torch.Tensor = 0,
    ) -> tuple[
        torch.Tensor, tuple[torch.Tensor, torch.Tensor] | dict[str, torch.Tensor]
    ]:
        """Run exact single-step sliding-window causal attention for decoding."""
        b, seq_len, _ = x_step.shape
        q, k, v = (
            self.qkv(x_step)
            .view(b, seq_len, 3, self.n_heads, self.head_dim)
            .permute(2, 0, 3, 1, 4)
        )
        if isinstance(kv_cache, dict):
            out = models.static_kv_step_attention(
                q,
                k,
                v,
                kv_cache,
                pos_idx=pos_idx,
                dropout_p=self.dropout,
                training=self.training,
            )
            out_flat = out.transpose(1, 2).reshape(b, seq_len, self.d_model)
            return self.out_drop(self.out_proj(out_flat)), kv_cache

        if kv_cache is not None:
            k_prev, v_prev = kv_cache
            k = torch.cat((k_prev, k), dim=-2)
            v = torch.cat((v_prev, v), dim=-2)
        if int(k.shape[-2]) > self.window_size:
            k = k[:, :, -self.window_size :, :]
            v = v[:, :, -self.window_size :, :]
        out = models._tpu_or_sdpa_attention(
            q,
            k,
            v,
            attn_mask=None,
            dropout_p=self.dropout,
            training=self.training,
        )
        out_flat = out.transpose(1, 2).reshape(b, seq_len, self.d_model)
        return self.out_drop(self.out_proj(out_flat)), (k, v)


class _CausalHybridBlock(nn.Module):
    """Shared causal residual block wrapping either GLA or LocalCausalAttention."""

    def __init__(
        self,
        d_model: int,
        mixer: layers.ChunkedGatedLinearAttention | _LocalCausalAttention,
        *,
        dropout: float = 0.0,
        use_film: bool = True,
        ff_mult: int = 3,
    ) -> None:
        super().__init__()
        self.d_model = int(d_model)
        self.use_film = bool(use_film)
        self.norm1 = itgpt_tx.ItgptRmsNorm(self.d_model)
        self.film1: models._FiLMLayer | None = (
            models._FiLMLayer(self.d_model) if self.use_film else None
        )
        self.mixer = mixer
        self.norm2 = itgpt_tx.ItgptRmsNorm(self.d_model)
        self.film2: models._FiLMLayer | None = (
            models._FiLMLayer(self.d_model) if self.use_film else None
        )
        ff_hidden = max(self.d_model, int(ff_mult) * self.d_model)
        self.ffn = nn.Sequential(
            nn.Linear(self.d_model, ff_hidden, bias=False),
            nn.SiLU(),
            nn.Dropout(float(dropout)),
            nn.Linear(ff_hidden, self.d_model, bias=False),
            nn.Dropout(float(dropout)),
        )

    def forward(
        self,
        x: torch.Tensor,
        cond: torch.Tensor | None = None,
        *,
        valid_mask: torch.Tensor | None = None,
        inter_tril: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Apply pre-norm FiLM + causal mixer + pre-norm FiLM + FFN."""
        h_in = (
            self.film1(x, cond) if (self.film1 is not None and cond is not None) else x
        )
        if isinstance(self.mixer, layers.ChunkedGatedLinearAttention):
            mix = self.mixer(
                self.norm1(h_in), valid_mask=valid_mask, inter_tril=inter_tril
            )
        else:
            mix = self.mixer(self.norm1(h_in), valid_mask=valid_mask)
        x = x + mix
        h_ff = (
            self.film2(x, cond) if (self.film2 is not None and cond is not None) else x
        )
        return x + self.ffn(self.norm2(h_ff))

    def forward_step(
        self,
        x_step: torch.Tensor,
        cond_step: torch.Tensor | None = None,
        state: Any = None,
        *,
        pos_idx: int | torch.Tensor = 0,
    ) -> tuple[torch.Tensor, Any]:
        """Apply single-step FiLM + cached/recurrent mixer + FiLM + FFN."""
        h_in = (
            self.film1(x_step, cond_step)
            if (self.film1 is not None and cond_step is not None)
            else x_step
        )
        if isinstance(self.mixer, _LocalCausalAttention):
            mix, next_state = self.mixer.forward_step(
                self.norm1(h_in), state, pos_idx=pos_idx
            )
        else:
            mix, next_state = self.mixer.forward_step(self.norm1(h_in), state)
        x = x_step + mix
        h_ff = (
            self.film2(x, cond_step)
            if (self.film2 is not None and cond_step is not None)
            else x
        )
        return x + self.ffn(self.norm2(h_ff)), next_state


class LocalCausalAttentionBlock(_CausalHybridBlock):
    """Sliding-window causal self-attention block with FiLM and SiLU FFN.

    Args:
        d_model: Model hidden width.
        n_heads: Attention head count.
        window_size: Causal sliding attention window length.
        dropout: Attention and FFN dropout probability.
        use_film: Enable auxiliary FiLM conditioning before attention and FFN norms.
        ff_mult: Hidden expansion factor for the SiLU FFN.
    """

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        *,
        window_size: int = 32,
        dropout: float = 0.0,
        use_film: bool = True,
        ff_mult: int = 3,
    ) -> None:
        super().__init__(
            d_model,
            _LocalCausalAttention(
                d_model,
                n_heads,
                window_size=window_size,
                dropout=dropout,
            ),
            dropout=dropout,
            use_film=use_film,
            ff_mult=ff_mult,
        )


def _resolve_divisor_heads(requested_heads: int, width: int) -> int:
    """Return the largest head count <= ``requested_heads`` dividing ``width``."""
    h = max(1, min(int(requested_heads), int(width)))
    while width % h != 0:
        h -= 1
    return h


def build_aux_k4_perm_table(
    aux_dim: int,
    *,
    hold_state_slice: tuple[int, int] | None = None,
    panel_recency_slice: tuple[int, int] | None = None,
    motif_slice: tuple[int, int] | None = None,
    foot_stance_slice: tuple[int, int] | None = None,
) -> torch.Tensor:
    """Build exact ``(4, aux_dim)`` column-permutation lookup matching ``mirror_aux``.

    Row ``m in {0, 1, 2, 3}`` yields the source aux indices for Klein-4
    symmetry ``m`` (identity, L<->R, D<->U, 180-deg rotation) bit-for-bit
    identically to :meth:`stepcovnet.stage2.trainers._K4BatchMirror.mirror_aux`.
    """
    dim = int(aux_dim)
    rows: list[list[int]] = []
    for mode in constants.MIRROR_MODES:
        perm = list(range(dim))
        p_perm = constants.MIRROR_PANEL_PERMS[mode]
        b_perm = [
            p * constants.N_PANEL_STATES + s
            for p in p_perm
            for s in range(constants.N_PANEL_STATES)
        ]
        if hold_state_slice is not None:
            lo, hi = hold_state_slice
            perm[lo:hi] = [lo + p for p in p_perm]
        if panel_recency_slice is not None:
            lo, hi = panel_recency_slice
            perm[lo:hi] = [lo + p for p in p_perm]
        if motif_slice is not None:
            lo, hi = motif_slice
            perm[lo + 3 : lo + 19] = [lo + 3 + idx for idx in b_perm]
            perm[lo + 19 : lo + 35] = [lo + 19 + idx for idx in b_perm]
            if (hi - lo) >= constants.MOTIF_V2_FEATURE_DIM:
                perm[lo + 48 : lo + 64] = [lo + 48 + idx for idx in b_perm]
                perm[lo + 64 : lo + 80] = [lo + 64 + idx for idx in b_perm]
        if foot_stance_slice is not None:
            lo, _ = foot_stance_slice
            l_src = [lo + 3 + p for p in p_perm]
            r_src = [lo + 7 + p for p in p_perm]
            if mode in (1, 3):
                perm[lo] = lo + 1
                perm[lo + 1] = lo
                perm[lo + 3 : lo + 7] = r_src
                perm[lo + 7 : lo + 11] = l_src
            else:
                perm[lo + 3 : lo + 7] = l_src
                perm[lo + 7 : lo + 11] = r_src
        rows.append(perm)
    return torch.tensor(rows, dtype=torch.long)


def build_cand_k4_perm_table(cand_dim: int) -> torch.Tensor:
    """Build exact ``(4, cand_dim)`` column-permutation lookup for Motif v3 candidates."""
    dim = int(cand_dim)
    rows: list[list[int]] = []
    for mode in constants.MIRROR_MODES:
        perm = list(range(dim))
        if dim >= constants.MOTIF_V3_CAND_DIM:
            p_perm = constants.MIRROR_PANEL_PERMS[mode]
            b_perm = [
                p * constants.N_PANEL_STATES + s
                for p in p_perm
                for s in range(constants.N_PANEL_STATES)
            ]
            perm[22:38] = [22 + idx for idx in b_perm]
            perm[39:55] = [39 + idx for idx in b_perm]
        rows.append(perm)
    return torch.tensor(rows, dtype=torch.long)


class _K4HybridBlock(nn.Module):
    """Causal per-stream GLA/DeltaNet/LocalAttn + cross-stream K4-equivariant FFN block."""

    def __init__(
        self,
        stream_dim: int,
        mixer: (
            layers.ChunkedGatedLinearAttention
            | deltanet.ChunkedGatedDeltaNet
            | _LocalCausalAttention
        ),
        *,
        dropout: float = 0.0,
        use_film: bool = True,
        ff_mult: int = 4,
    ) -> None:
        super().__init__()
        self.stream_dim = int(stream_dim)
        self.use_film = bool(use_film)
        self.norm1 = itgpt_tx.ItgptRmsNorm(self.stream_dim)
        self.film1: models._FiLMLayer | None = (
            models._FiLMLayer(self.stream_dim) if self.use_film else None
        )
        self.mixer = mixer
        self.norm2 = itgpt_tx.ItgptRmsNorm(self.stream_dim)
        self.film2: models._FiLMLayer | None = (
            models._FiLMLayer(self.stream_dim) if self.use_film else None
        )
        ff_hidden = max(self.stream_dim, int(ff_mult) * self.stream_dim)
        self.ffn_in = layers.K4EquivariantLinear(self.stream_dim, ff_hidden, bias=False)
        self.ffn_drop1 = nn.Dropout(float(dropout))
        self.ffn_out = layers.K4EquivariantLinear(
            ff_hidden, self.stream_dim, bias=False
        )
        self.ffn_drop2 = nn.Dropout(float(dropout))

    def forward(
        self,
        x: torch.Tensor,
        cond: torch.Tensor | None = None,
        *,
        valid_mask: torch.Tensor | None = None,
        valid_mask_flat: torch.Tensor | None = None,
        inter_tril: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Transform ``(B, L, 4, D_g)`` equivariantly and causally."""
        b, seq_len, n_g, d_g = x.shape
        if seq_len == 0:
            return x
        h_in = (
            self.film1(x, cond) if (self.film1 is not None and cond is not None) else x
        )
        h_flat = self.norm1(h_in).transpose(1, 2).reshape(b * n_g, seq_len, d_g)
        if valid_mask_flat is not None:
            vm_flat: torch.Tensor | None = valid_mask_flat
        elif valid_mask is not None:
            vm_flat = (
                valid_mask.unsqueeze(1)
                .expand(b, n_g, seq_len)
                .reshape(b * n_g, seq_len)
            )
        else:
            vm_flat = None
        if isinstance(self.mixer, layers.ChunkedGatedLinearAttention):
            mix_flat = self.mixer(h_flat, valid_mask=vm_flat, inter_tril=inter_tril)
        else:
            mix_flat = self.mixer(h_flat, valid_mask=vm_flat)
        mix = mix_flat.view(b, n_g, seq_len, d_g).transpose(1, 2)
        x = x + mix
        h_ff = (
            self.film2(x, cond) if (self.film2 is not None and cond is not None) else x
        )
        ff_out = self.ffn_drop2(
            self.ffn_out(self.ffn_drop1(nn_func.silu(self.ffn_in(self.norm2(h_ff)))))
        )
        return x + ff_out

    def forward_step(
        self,
        x_step: torch.Tensor,
        cond_step: torch.Tensor | None = None,
        state: Any = None,
        *,
        pos_idx: int | torch.Tensor = 0,
    ) -> tuple[torch.Tensor, Any]:
        """Transform ``(B, 1, 4, D_g)`` equivariantly for one decoding step."""
        b, seq_len, n_g, d_g = x_step.shape
        h_in = (
            self.film1(x_step, cond_step)
            if (self.film1 is not None and cond_step is not None)
            else x_step
        )
        h_flat = self.norm1(h_in).transpose(1, 2).reshape(b * n_g, seq_len, d_g)
        if isinstance(self.mixer, _LocalCausalAttention):
            mix_flat, next_state = self.mixer.forward_step(
                h_flat, state, pos_idx=pos_idx
            )
        else:
            mix_flat, next_state = self.mixer.forward_step(h_flat, state)
        mix = mix_flat.view(b, n_g, seq_len, d_g).transpose(1, 2)
        x = x_step + mix
        h_ff = (
            self.film2(x, cond_step)
            if (self.film2 is not None and cond_step is not None)
            else x
        )
        ff_out = self.ffn_drop2(
            self.ffn_out(self.ffn_drop1(nn_func.silu(self.ffn_in(self.norm2(h_ff)))))
        )
        return x + ff_out, next_state
