"""Stage-2A Bidirectional Full-Song Note-Kind Planner & Viterbi Legal Span Decoder."""

from __future__ import annotations

import collections.abc
import dataclasses
import gc
import logging
import pathlib
import threading
from typing import Any

import numpy as np
import torch
from torch import nn
from torch.nn import functional as fn

from stepcovnet.core import hold_duration, preset_validators
from stepcovnet.stage2 import constants as s2_const
from stepcovnet.stage2.kind_planner import backbones
from stepcovnet.stage2.kind_planner import features as feat

resolve_kind_planner_spec = preset_validators.resolve_kind_planner_spec

N_ACTIVE_NOTE_KINDS = (
    s2_const.N_ACTIVE_NOTE_KINDS
)  # 0=single_tap, 1=jump_or_hand, 2=hold_start, 3=hold_end
STAGE2A_POSTERIOR_DIM = (
    N_ACTIVE_NOTE_KINDS + 1
)  # [log_p_tap, log_p_jump, log_p_hs, log_p_he, logit_hold_active]
# Empirical 4-way active note-kind prior over the 8,182-chart (3,490,861-step) training pool
STAGE2A_TRAIN_KIND_PRIOR: tuple[float, float, float, float] = (
    0.831654,
    0.036010,
    0.075289,
    0.057047,
)
STAGE2A_LOG_TRAIN_KIND_PRIOR: np.ndarray = np.log(
    np.asarray(STAGE2A_TRAIN_KIND_PRIOR, dtype=np.float64)
).astype(np.float32)
STAGE2A_LOG_TRAIN_KIND_PRIOR.setflags(write=False)
STAGE2A_TRAIN_KIND_PRIOR_BY_DIFF: dict[str, tuple[float, float, float, float]] = {
    "beginner": (0.89202, 0.03902, 0.03810, 0.03086),
    "easy": (0.84467, 0.02916, 0.07332, 0.05285),
    "medium": (0.83838, 0.02837, 0.07709, 0.05617),
    "hard": (0.83691, 0.03060, 0.07586, 0.05663),
    "challenge": (0.81621, 0.04357, 0.07871, 0.06151),
}


@dataclasses.dataclass(frozen=True)
class KindPlannerConfig:
    """Architecture hyperparameters for :class:`BidirectionalNoteKindPlanner`."""

    d_model: int = 256
    n_heads: int = 8
    n_layers: int = 6
    ffn_mult: int = 4
    conv_kernel: int = 7
    dropout: float = 0.20
    audio_dropout: float = 0.25
    use_stems48: bool = False
    use_accomp_hpss48: bool = False
    use_spectral48_44k: bool = False
    use_chart_rate_head: bool = False
    drop_raw_meter: bool = False
    use_pack_invariant_rhythm: bool = False
    causal: bool = False
    rhythm_dim: int = feat.RHYTHM_FEATURE_DIM
    muq_dim: int = feat.MUQ_POOLED_DIM
    stems_dim: int = feat.STEMS_POOLED_DIM
    accomp_hpss_dim: int = feat.ACCOMP_HPSS_POOLED_DIM
    spectral_dim: int = feat.SPECTRAL48_44K_POOLED_DIM
    arch: str = "conformer"
    use_style_film: bool = False
    style_cond_dropout_prob: float = 0.0
    use_hold_dur_head: bool = False
    hold_dur_num_buckets: int = hold_duration.HOLD_DUR_NUM_BUCKETS


def _apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """Apply rotary positional embeddings to ``x`` of shape ``(B, H, T, D)``."""
    cos = cos.to(dtype=x.dtype)
    sin = sin.to(dtype=x.dtype)
    d_half = x.shape[-1] // 2
    x1 = x[..., :d_half]
    x2 = x[..., d_half:]
    return torch.cat([x1 * cos - x2 * sin, x2 * cos + x1 * sin], dim=-1)


class _RotaryEmbedding(nn.Module):
    """Precomputed RoPE cache for arbitrary full-song step lengths."""

    def __init__(self, head_dim: int, base: float = 10000.0) -> None:
        super().__init__()
        inv_freq = 1.0 / (
            base
            ** (torch.arange(0, head_dim, 2, dtype=torch.float32) / float(head_dim))
        )
        self.register_buffer("inv_freq", inv_freq, persistent=False)

    def forward(
        self, seq_len: int, device: torch.device, dtype: torch.dtype
    ) -> tuple[torch.Tensor, torch.Tensor]:
        inv_freq = self.inv_freq
        assert isinstance(inv_freq, torch.Tensor)
        pos = torch.arange(seq_len, device=device, dtype=inv_freq.dtype)
        freqs = torch.outer(pos, inv_freq)  # (T, D/2)
        cos = freqs.cos().to(dtype)[None, None, :, :]
        sin = freqs.sin().to(dtype)[None, None, :, :]
        return cos, sin


def _masked_group_norm(
    y: torch.Tensor,
    valid_mask: torch.Tensor,
    gn: nn.GroupNorm,
) -> torch.Tensor:
    """GroupNorm over valid time steps only (matches nn.GroupNorm when unpadded)."""
    bsz, d_model, seq_len = y.shape
    g = gn.num_groups
    c = d_model // g
    y_f = y.float().view(bsz, g, c, seq_len)
    m = valid_mask.view(bsz, 1, 1, seq_len).to(dtype=torch.float32)
    denom = (m.sum(dim=-1, keepdim=True) * float(c)).clamp_min(1.0)
    mean = (y_f * m).sum(dim=(2, 3), keepdim=True) / denom
    diff = (y_f - mean) * m
    var = (diff * diff).sum(dim=(2, 3), keepdim=True) / denom
    out = ((y_f - mean) * torch.rsqrt(var + gn.eps)).view(bsz, d_model, seq_len)
    assert gn.weight is not None and gn.bias is not None
    out = out * gn.weight.float().view(1, d_model, 1) + gn.bias.float().view(
        1, d_model, 1
    )
    return (out * valid_mask.unsqueeze(1).to(dtype=torch.float32)).to(dtype=y.dtype)


class _BiConformerBlock(nn.Module):
    """Bidirectional RoPE-SDPA attention + gated depthwise conv + SwiGLU FFN."""

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        ffn_dim: int,
        conv_kernel: int,
        dropout: float,
        dilation: int = 1,
        causal: bool = False,
    ) -> None:
        super().__init__()
        assert d_model % n_heads == 0
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.dropout = float(dropout)
        self.causal = bool(causal)
        self._causal_left_pad = (conv_kernel - 1) * dilation

        self.norm1 = nn.LayerNorm(d_model)
        self.qkv = nn.Linear(d_model, 3 * d_model, bias=False)
        self.out_proj = nn.Linear(d_model, d_model, bias=False)
        self.drop1 = nn.Dropout(dropout)

        # Conformer depthwise separable conv branch (captures local HoldStart..HoldEnd & streams)
        self.norm_conv = nn.LayerNorm(d_model)
        self.conv_pw1 = nn.Linear(d_model, 2 * d_model)
        pad = 0 if self.causal else ((conv_kernel - 1) * dilation) // 2
        self.conv_dw = nn.Conv1d(
            d_model,
            d_model,
            kernel_size=conv_kernel,
            padding=pad,
            dilation=dilation,
            groups=d_model,
        )
        self.conv_norm: nn.Module = (
            nn.LayerNorm(d_model) if self.causal else nn.GroupNorm(8, d_model)
        )
        self.conv_pw2 = nn.Linear(d_model, d_model)
        self.drop_conv = nn.Dropout(dropout)

        # SwiGLU feed-forward
        self.norm2 = nn.LayerNorm(d_model)
        self.ffn_gate = nn.Linear(d_model, 2 * ffn_dim, bias=False)
        self.ffn_down = nn.Linear(ffn_dim, d_model, bias=False)
        self.drop2 = nn.Dropout(dropout)

    def forward(
        self,
        x: torch.Tensor,
        *,
        valid_mask: torch.Tensor,
        attn_mask: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
    ) -> torch.Tensor:
        bsz, seq_len, d_model = x.shape

        # 1. Bidirectional RoPE Multi-Head Self-Attention (Flash/SDPA)
        h = self.norm1(x)
        qkv = self.qkv(h).view(bsz, seq_len, 3, self.n_heads, self.head_dim)
        q, k, v = qkv.unbind(dim=2)
        q = _apply_rope(q.transpose(1, 2), cos, sin)
        k = _apply_rope(k.transpose(1, 2), cos, sin)
        v = v.transpose(1, 2)
        if attn_mask.is_floating_point() and attn_mask.dtype != q.dtype:
            attn_mask = attn_mask.to(dtype=q.dtype)
        attn_out = fn.scaled_dot_product_attention(
            q,
            k,
            v,
            attn_mask=attn_mask,
            dropout_p=self.dropout if self.training else 0.0,
            is_causal=False,
        )
        attn_out = attn_out.transpose(1, 2).contiguous().view(bsz, seq_len, d_model)
        x = x + self.drop1(self.out_proj(attn_out))

        # 2. Masked depthwise conv branch (zero padded steps before conv so no bleed)
        c_in = self.norm_conv(x) * valid_mask.unsqueeze(-1)
        c_a, c_g = self.conv_pw1(c_in).chunk(2, dim=-1)
        c_h = ((c_a * torch.sigmoid(c_g)) * valid_mask.unsqueeze(-1)).transpose(
            1, 2
        )  # (B, D, T)
        if self.causal and self._causal_left_pad > 0:
            c_h = fn.pad(c_h, (self._causal_left_pad, 0))
        c_h = self.conv_dw(c_h)
        if self.causal:
            c_h = fn.silu(self.conv_norm(c_h.transpose(1, 2)))
        else:
            assert isinstance(self.conv_norm, nn.GroupNorm)
            c_h = fn.silu(
                _masked_group_norm(c_h, valid_mask, self.conv_norm)
            ).transpose(1, 2)
        c_h = c_h * valid_mask.unsqueeze(-1)
        x = x + self.drop_conv(self.conv_pw2(c_h))

        # 3. SwiGLU FFN
        f_a, f_g = self.ffn_gate(self.norm2(x)).chunk(2, dim=-1)
        x = x + self.drop2(self.ffn_down(fn.silu(f_g) * f_a))
        return x


class BidirectionalNoteKindPlanner(nn.Module):
    """Full-song bidirectional Stage-2A Note-Kind + Hold-Active + Jump planner."""

    def __init__(self, cfg: KindPlannerConfig) -> None:
        super().__init__()
        self.cfg = cfg
        d = int(cfg.d_model)

        self.rhythm_proj = nn.Sequential(
            nn.LayerNorm(cfg.rhythm_dim),
            nn.Linear(cfg.rhythm_dim, d),
            nn.SiLU(),
            nn.Linear(d, d),
        )
        self.muq_proj = nn.Sequential(
            nn.LayerNorm(cfg.muq_dim),
            nn.Dropout(cfg.audio_dropout),
            nn.Linear(cfg.muq_dim, d),
            nn.SiLU(),
            nn.Linear(d, d),
        )
        if cfg.use_stems48:
            self.stems_proj: nn.Module | None = nn.Sequential(
                nn.LayerNorm(cfg.stems_dim),
                nn.Dropout(cfg.audio_dropout),
                nn.Linear(cfg.stems_dim, d),
                nn.SiLU(),
                nn.Linear(d, d),
            )
        else:
            self.stems_proj = None
        if cfg.use_accomp_hpss48:
            self.accomp_hpss_proj: nn.Module | None = nn.Sequential(
                nn.LayerNorm(cfg.accomp_hpss_dim),
                nn.Dropout(cfg.audio_dropout),
                nn.Linear(cfg.accomp_hpss_dim, d),
                nn.SiLU(),
                nn.Linear(d, d),
            )
        else:
            self.accomp_hpss_proj = None
        if cfg.use_spectral48_44k:
            self.spectral_proj: nn.Module | None = nn.Sequential(
                nn.LayerNorm(cfg.spectral_dim),
                nn.Dropout(cfg.audio_dropout),
                nn.Linear(cfg.spectral_dim, d),
                nn.SiLU(),
                nn.Linear(d, d),
            )
        else:
            self.spectral_proj = None

        self.in_norm = nn.LayerNorm(d)
        self.in_drop = nn.Dropout(cfg.dropout)
        self._arch = backbones.validate_arch(cfg.arch)
        backbones.validate_style_cond_dropout_prob(cfg.style_cond_dropout_prob)
        if self._arch == "bi_deltanet" and cfg.causal:
            raise ValueError("arch='bi_deltanet' requires causal=False")
        if self._arch == "conformer":
            self.rope: _RotaryEmbedding | None = _RotaryEmbedding(d // cfg.n_heads)
            self.blocks: nn.ModuleList | None = nn.ModuleList(
                [
                    _BiConformerBlock(
                        d_model=d,
                        n_heads=cfg.n_heads,
                        ffn_dim=d * cfg.ffn_mult,
                        conv_kernel=cfg.conv_kernel,
                        dropout=cfg.dropout,
                        dilation=1 if (i % 2 == 0) else 2,
                        causal=bool(cfg.causal),
                    )
                    for i in range(cfg.n_layers)
                ]
            )
            self.bideltanet_stack: backbones.BiDeltaNetStack | None = None
        else:
            self.rope = None
            self.blocks = None
            self.bideltanet_stack = backbones.BiDeltaNetStack(
                d_model=d,
                n_heads=cfg.n_heads,
                n_layers=cfg.n_layers,
                ffn_dim=d * cfg.ffn_mult,
                dropout=cfg.dropout,
            )
        self.style_film: backbones.StyleFiLM | None = (
            backbones.StyleFiLM(d) if cfg.use_style_film else None
        )
        self.final_norm = nn.LayerNorm(d)
        self.kind_head = nn.Linear(d, N_ACTIVE_NOTE_KINDS)
        self.hold_active_head = nn.Linear(d, 1)
        self.is_jump_head = nn.Linear(d, 1)
        self.chart_rate_head: nn.Module | None = (
            nn.Linear(d, 2) if cfg.use_chart_rate_head else None
        )
        self.hold_dur_head: nn.Module | None = (
            nn.Linear(d, int(cfg.hold_dur_num_buckets))
            if cfg.use_hold_dur_head
            else None
        )

    def forward(
        self,
        rhythm: torch.Tensor,
        muq: torch.Tensor,
        *,
        valid_mask: torch.Tensor,
        stems: torch.Tensor | None = None,
        accomp_hpss: torch.Tensor | None = None,
        spectral: torch.Tensor | None = None,
        style_cond: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        """Forward pass over padded full-song sequences ``(B, T, ...)``.

        Args:
            rhythm: ``(B, T, rhythm_dim)`` float tensor.
            muq: ``(B, T, muq_dim)`` float tensor.
            valid_mask: ``(B, T)`` bool tensor (True for real steps, False for pad).
            stems: Optional ``(B, T, stems_dim)`` float tensor when ``use_stems48=True``.
            accomp_hpss: Optional ``(B, T, accomp_hpss_dim)`` tensor when
                ``use_accomp_hpss48=True``.
            spectral: Optional ``(B, T, spectral_dim)`` tensor when
                ``use_spectral48_44k=True``.
            style_cond: Optional ``(B, 2)`` target ``[hs_rate, jmp_rate]`` tensor
                used only when ``use_style_film=True`` (``None`` = unconditioned).

        Returns:
            Dict with ``kind_logits (B, T, 4)``, ``hold_active_logits (B, T)``,
            ``is_jump_logits (B, T)``, optional ``chart_rate_logits (B, 2)``, and
            optional ``hold_dur_logits (B, T, hold_dur_num_buckets)``.
        """
        x = self.rhythm_proj(rhythm) + self.muq_proj(muq)
        if self.stems_proj is not None:
            if stems is None:
                raise ValueError("stems tensor is required when use_stems48=True")
            x = x + self.stems_proj(stems)
        if self.accomp_hpss_proj is not None:
            if accomp_hpss is None:
                raise ValueError(
                    "accomp_hpss tensor is required when use_accomp_hpss48=True"
                )
            x = x + self.accomp_hpss_proj(accomp_hpss)
        if self.spectral_proj is not None:
            if spectral is None:
                raise ValueError(
                    "spectral tensor is required when use_spectral48_44k=True"
                )
            x = x + self.spectral_proj(spectral)

        mask_f = valid_mask.to(x.dtype)
        x = self.in_drop(self.in_norm(x)) * mask_f.unsqueeze(-1)
        if self.style_film is not None:
            x = self.style_film(
                x,
                valid_mask,
                style_cond,
                dropout_prob=float(self.cfg.style_cond_dropout_prob),
            )

        if self._arch == "conformer":
            assert self.rope is not None and self.blocks is not None
            seq_len = int(x.shape[1])
            cos, sin = self.rope(seq_len, x.device, x.dtype)
            # Always pass key padding mask directly (no host sync / dynamo graph break).
            # Use an additive floating bias (0 / -inf) instead of bool so Turing SM 7.5
            # (RTX 2080 / T4) stays on CUTLASS mem_efficient_sdp instead of MATH fallback.
            # Unmask column 0 on all-masked rows so softmax/grad stay finite (no NaNs).
            mask_bool = valid_mask[:, None, None, :].to(dtype=torch.bool)
            if self.cfg.causal:
                causal_tri = torch.ones(
                    (seq_len, seq_len), device=x.device, dtype=torch.bool
                ).tril()
                mask_bool = mask_bool & causal_tri[None, None, :, :]
            no_valid = ~mask_bool.any(dim=-1, keepdim=True)
            first_col = (torch.arange(seq_len, device=x.device) == 0).view(
                1, 1, 1, seq_len
            )
            mask_bool = mask_bool | (no_valid & first_col)
            zeros = torch.zeros((), dtype=x.dtype, device=x.device)
            neg_inf = torch.full((), float("-inf"), dtype=x.dtype, device=x.device)
            attn_mask = torch.where(mask_bool, zeros, neg_inf)

            for block in self.blocks:
                x = block(x, valid_mask=mask_f, attn_mask=attn_mask, cos=cos, sin=sin)
        else:
            assert self.bideltanet_stack is not None
            x = self.bideltanet_stack(x, valid_mask=valid_mask)

        h = self.final_norm(x)
        out: dict[str, torch.Tensor] = {
            "kind_logits": self.kind_head(h),
            "hold_active_logits": self.hold_active_head(h).squeeze(-1),
            "is_jump_logits": self.is_jump_head(h).squeeze(-1),
        }
        if self.chart_rate_head is not None:
            denom = mask_f.sum(dim=1, keepdim=True).clamp_min(1.0)
            h_pool = (h * mask_f.unsqueeze(-1)).sum(dim=1) / denom
            out["chart_rate_logits"] = self.chart_rate_head(h_pool)
        if self.hold_dur_head is not None:
            out["hold_dur_logits"] = self.hold_dur_head(h)
        return out


def viterbi_decode_note_kinds(
    kind_logits: np.ndarray,
    hold_active_logits: np.ndarray | None = None,
    *,
    w_hold_active: float = 0.5,
    hold_start_bias: float = 0.0,
    jump_bias: float = 0.0,
    allow_stay_holding_on_he: bool = False,
) -> np.ndarray:
    """Exact O(N) 2-state Viterbi legal decoder over full-song note kinds.

    States ``s_t in {0=free, 1=holding}`` represent whether a hold is active
    entering step ``t``. Enforces:
    - ``hold_end (3)`` is illegal when ``s_t == 0``.
    - Terminal state ``s_N == 0`` (zero dangling holds at end of song).
    - Every ``hold_start (2)`` enters ``s_{t+1} == 1`` and pairs with a downstream
      ``hold_end (3)`` weighted jointly by ``hold_active_logits`` across the span.

    Args:
        kind_logits: Float array ``(N, 4)`` raw logits ``[tap, jump, hs, he]``.
        hold_active_logits: Optional float array ``(N,)`` logits for active hold
            during interval ``[t, t+1)``.
        w_hold_active: Weight on interval hold-active log-probabilities.
        hold_start_bias: Optional additive logit bias on ``hold_start (2)``.
        jump_bias: Optional additive logit bias on ``jump (1)``.
        allow_stay_holding_on_he: Whether ``hold_end (3)`` may stay in state 1
            (overlapping multi-holds, penalized slightly unless ``hold_active`` favors it).

    Returns:
        Int64 array ``(N,)`` of legal note kinds in ``0..3``.
    """
    logits = np.asarray(kind_logits, dtype=np.float64)
    n = int(logits.shape[0])
    if n == 0:
        return np.zeros((0,), dtype=np.int64)
    if n == 1:
        # Single-step chart cannot legally start+end a hold
        s0 = logits[0].copy()
        s0[1] += float(jump_bias)
        return np.array([1 if s0[1] > s0[0] else 0], dtype=np.int64)

    # Log-softmax per step
    shifted = logits - np.max(logits, axis=-1, keepdims=True)
    log_p = shifted - np.log(np.sum(np.exp(shifted), axis=-1, keepdims=True))
    log_p[:, 1] += float(jump_bias)
    log_p[:, 2] += float(hold_start_bias)

    # Interval hold-active log-probabilities
    if hold_active_logits is not None and float(w_hold_active) > 0.0:
        ha = np.asarray(hold_active_logits, dtype=np.float64)
        # Stable log_sigmoid(x) and log_sigmoid(-x)
        log_ha1 = -np.logaddexp(0.0, -ha) * float(w_hold_active)
        log_ha0 = -np.logaddexp(0.0, ha) * float(w_hold_active)
    else:
        log_ha1 = np.zeros(n, dtype=np.float64)
        log_ha0 = np.zeros(n, dtype=np.float64)

    neg_inf = -1e18
    dp = np.full((n + 1, 2), neg_inf, dtype=np.float64)
    bp_prev = np.zeros((n, 2), dtype=np.int64)
    bp_kind = np.zeros((n, 2), dtype=np.int64)
    dp[0, 0] = 0.0

    for t in range(n):
        p0, p1, p2, p3 = log_p[t, 0], log_p[t, 1], log_p[t, 2], log_p[t, 3]
        h0, h1 = log_ha0[t], log_ha1[t]
        is_last = t == (n - 1)

        # Transitions into next_state = 0 (free after step t):
        # 1) prev=0, tap/jump -> next=0
        best_0_k = 0 if p0 >= p1 else 1
        cand_00 = dp[t, 0] + (p0 if p0 >= p1 else p1) + h0
        # 2) prev=1, hold_end -> next=0
        cand_10 = dp[t, 1] + p3 + h0
        if cand_00 >= cand_10:
            dp[t + 1, 0] = cand_00
            bp_prev[t, 0] = 0
            bp_kind[t, 0] = best_0_k
        else:
            dp[t + 1, 0] = cand_10
            bp_prev[t, 0] = 1
            bp_kind[t, 0] = 3

        if is_last:
            # Terminal constraint: must finish in state 0 (no dangling hold)
            dp[t + 1, 1] = neg_inf
            continue

        # Transitions into next_state = 1 (holding after step t):
        # 1) prev=0, hold_start -> next=1
        cand_01 = dp[t, 0] + p2 + h1
        # 2) prev=1, tap/jump/hold_start/(optional hold_end) -> next=1
        best_11_k = 0
        best_11_lp = p0
        if p1 > best_11_lp:
            best_11_k, best_11_lp = 1, p1
        if p2 > best_11_lp:
            best_11_k, best_11_lp = 2, p2
        if allow_stay_holding_on_he and (p3 - 0.5) > best_11_lp:
            best_11_k, best_11_lp = 3, p3 - 0.5
        cand_11 = dp[t, 1] + best_11_lp + h1

        if cand_01 >= cand_11:
            dp[t + 1, 1] = cand_01
            bp_prev[t, 1] = 0
            bp_kind[t, 1] = 2
        else:
            dp[t + 1, 1] = cand_11
            bp_prev[t, 1] = 1
            bp_kind[t, 1] = best_11_k

    out = np.zeros(n, dtype=np.int64)
    state = 0
    for t in range(n - 1, -1, -1):
        out[t] = bp_kind[t, state]
        state = int(bp_prev[t, state])
    return out


def _binary_f1(tp: int, fp: int, fn: int) -> float:
    denom = 2 * tp + fp + fn
    return float(2 * tp / denom) if denom > 0 else 0.0


def evaluate_note_kind_predictions(
    pred_kinds_list: list[np.ndarray],
    gt_kinds_list: list[np.ndarray],
    gt_is_jump_list: list[np.ndarray] | None = None,
    pred_is_jump_list: list[np.ndarray] | None = None,
) -> dict[str, float]:
    """Compute exact StepCOVNet oracle_onsets Note-Kind / HoldF1 / JumpF1 / legality metrics."""
    n_total = 0
    kind_ok = 0
    hs_tp = hs_fp = hs_fn = 0
    he_tp = he_fp = he_fn = 0
    jmp_tp = jmp_fp = jmp_fn = 0
    illegal_he = 0
    dangling_holds = 0
    pred_hs_total = 0
    gt_hs_total = 0
    pred_jmp_total = 0
    gt_jmp_total = 0

    for i, (pk, gk) in enumerate(zip(pred_kinds_list, gt_kinds_list, strict=True)):
        p = np.asarray(pk, dtype=np.int64)
        g = np.asarray(gk, dtype=np.int64)
        n_total += int(g.shape[0])
        kind_ok += int(np.sum(p == g))

        p_hs = p == 2
        g_hs = g == 2
        hs_tp += int(np.sum(p_hs & g_hs))
        hs_fp += int(np.sum(p_hs & (~g_hs)))
        hs_fn += int(np.sum((~p_hs) & g_hs))
        pred_hs_total += int(np.sum(p_hs))
        gt_hs_total += int(np.sum(g_hs))

        p_he = p == 3
        g_he = g == 3
        he_tp += int(np.sum(p_he & g_he))
        he_fp += int(np.sum(p_he & (~g_he)))
        he_fn += int(np.sum((~p_he) & g_he))

        p_jmp = (
            np.asarray(pred_is_jump_list[i], dtype=bool)
            if pred_is_jump_list is not None
            else (p == 1)
        )
        g_jmp = (
            np.asarray(gt_is_jump_list[i], dtype=bool)
            if gt_is_jump_list is not None
            else (g == 1)
        )
        jmp_tp += int(np.sum(p_jmp & g_jmp))
        jmp_fp += int(np.sum(p_jmp & (~g_jmp)))
        jmp_fn += int(np.sum((~p_jmp) & g_jmp))
        pred_jmp_total += int(np.sum(p_jmp))
        gt_jmp_total += int(np.sum(g_jmp))

        # Check 2-state hold legality
        holding = False
        for k in p:
            if k == 2:
                holding = True
            elif k == 3:
                if not holding:
                    illegal_he += 1
                holding = False
        if holding:
            dangling_holds += 1

    inv_n = 1.0 / max(n_total, 1)
    return {
        "n_steps": float(n_total),
        "kind_acc": float(kind_ok) * inv_n,
        "hold_start_f1": _binary_f1(hs_tp, hs_fp, hs_fn),
        "hold_end_f1": _binary_f1(he_tp, he_fp, he_fn),
        "jump_f1": _binary_f1(jmp_tp, jmp_fp, jmp_fn),
        "pred_hs_rate": float(pred_hs_total) * inv_n,
        "gt_hs_rate": float(gt_hs_total) * inv_n,
        "pred_jmp_rate": float(pred_jmp_total) * inv_n,
        "gt_jmp_rate": float(gt_jmp_total) * inv_n,
        "illegal_he": float(illegal_he),
        "dangling_holds": float(dangling_holds),
    }


_LOGGER = logging.getLogger(__name__)
_PLANNER_CACHE_LOCK = threading.RLock()
_PLANNER_CACHE: dict[tuple[str, str], BidirectionalNoteKindPlanner] = {}
_PLANNER_USES_STEMS48_CACHE: dict[tuple[str, int, int], bool] = {}
_PLANNER_FLAGS_CACHE: dict[tuple[str, int, int], dict[str, bool]] = {}


def _canonical_planner_device_key(dev: torch.device) -> str:
    """Return canonical cache key string so ``cuda`` and ``cuda:0`` share one entry."""
    if dev.type == "cuda" and dev.index is None and torch.cuda.is_available():
        return f"cuda:{int(torch.cuda.current_device())}"
    return str(dev)


def _resolve_ckpt_paths_arg(
    ckpt_path: str | pathlib.Path | collections.abc.Sequence[str | pathlib.Path] | None,
    weights: collections.abc.Sequence[float] | None = None,
) -> tuple[tuple[str, ...], tuple[float, ...]]:
    """Resolve a single path, path sequence, or ``None`` with optional weights."""
    if ckpt_path is None:
        return resolve_kind_planner_spec(None, None, weights)
    if isinstance(ckpt_path, (str, pathlib.Path)):
        return resolve_kind_planner_spec(ckpt_path, None, weights)
    return resolve_kind_planner_spec(None, ckpt_path, weights)


def _sigmoid_f64(logits: np.ndarray) -> np.ndarray:
    """Numerically stable float64 sigmoid matching Stage-2A inference clipping."""
    return 1.0 / (1.0 + np.exp(-np.clip(logits.astype(np.float64), -40.0, 40.0)))


def _blend_kind_planner_outputs(
    member_outputs: collections.abc.Sequence[
        tuple[np.ndarray, np.ndarray, np.ndarray, tuple[float, float] | None]
    ],
    weights: collections.abc.Sequence[float],
) -> tuple[
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    tuple[float, float] | None,
]:
    """Blend per-member ``(log_p4, logit_ha, logit_jmp, chart_rates)`` in probability space."""
    first_lp = member_outputs[0][0]
    n_steps = int(first_lp.shape[0])
    if n_steps == 0:
        empty = np.zeros((0,), dtype=np.float32)
        return (
            empty,
            empty,
            empty,
            np.zeros((0, STAGE2A_POSTERIOR_DIM), dtype=np.float32),
            None,
        )
    p4_blend = np.zeros((n_steps, N_ACTIVE_NOTE_KINDS), dtype=np.float64)
    p_ha_blend = np.zeros((n_steps,), dtype=np.float64)
    p_jmp_blend = np.zeros((n_steps,), dtype=np.float64)
    cr_w_sum = 0.0
    cr_jmp_sum = 0.0
    cr_hold_sum = 0.0
    for (lp_m, ha_m, lj_m, cr_m), w_m in zip(member_outputs, weights, strict=True):
        wf = float(w_m)
        p4_blend += wf * np.exp(lp_m.astype(np.float64))
        p_ha_blend += wf * _sigmoid_f64(ha_m)
        p_jmp_blend += wf * _sigmoid_f64(lj_m)
        if cr_m is not None:
            cr_w_sum += wf
            cr_jmp_sum += wf * float(cr_m[0])
            cr_hold_sum += wf * float(cr_m[1])
    lp_blend = np.log(np.clip(p4_blend, 1e-7, 1.0)).astype(np.float32)
    p4_f32 = p4_blend.astype(np.float32)
    p_ha_clip = np.clip(p_ha_blend, 1e-6, 1.0 - 1e-6)
    ha_logit_blend = np.log(p_ha_clip / (1.0 - p_ha_clip)).astype(np.float32)
    p_jmp_out = p_jmp_blend.astype(np.float32)
    posteriors = pack_stage2a_posteriors(lp_blend, ha_logit_blend)
    chart_rates = (
        (float(cr_jmp_sum / cr_w_sum), float(cr_hold_sum / cr_w_sum))
        if cr_w_sum > 0.0
        else None
    )
    return p4_f32[:, 2], p4_f32[:, 3], p_jmp_out, posteriors, chart_rates


def _single_kind_planner_feature_flags(
    ckpt_path: str | pathlib.Path,
) -> dict[str, bool]:
    """Return cached boolean feature flags for one Stage-2A checkpoint."""
    defaults = {
        "use_stems48": False,
        "use_accomp_hpss48": False,
        "use_spectral48_44k": False,
        "use_chart_rate_head": False,
        "drop_raw_meter": False,
        "use_pack_invariant_rhythm": False,
    }
    resolved = pathlib.Path(ckpt_path).resolve()
    stat = resolved.stat()
    meta_key = (str(resolved), int(stat.st_mtime_ns), int(stat.st_size))
    with _PLANNER_CACHE_LOCK:
        cached = _PLANNER_FLAGS_CACHE.get(meta_key)
    if cached is not None:
        return dict(cached)
    ckpt = torch.load(resolved, map_location="cpu", weights_only=True)
    mcfg = ckpt.get("model_cfg", {})
    flags = {k: bool(mcfg.get(k, False)) for k in defaults}
    with _PLANNER_CACHE_LOCK:
        _PLANNER_FLAGS_CACHE[meta_key] = flags
        _PLANNER_USES_STEMS48_CACHE[meta_key] = flags["use_stems48"]
    return dict(flags)


def kind_planner_feature_flags(
    ckpt_path: str | pathlib.Path | collections.abc.Sequence[str | pathlib.Path] | None,
) -> dict[str, bool]:
    """Return cached boolean feature flags (logical OR for multi-model ensembles)."""
    defaults = {
        "use_stems48": False,
        "use_accomp_hpss48": False,
        "use_spectral48_44k": False,
        "use_chart_rate_head": False,
        "drop_raw_meter": False,
        "use_pack_invariant_rhythm": False,
    }
    paths, _ = _resolve_ckpt_paths_arg(ckpt_path)
    if not paths:
        return defaults
    merged = dict(defaults)
    for member_path in paths:
        mflags = _single_kind_planner_feature_flags(member_path)
        for k in merged:
            merged[k] = merged[k] or mflags[k]
    return merged


def kind_planner_requires_stems48(
    ckpt_path: str | pathlib.Path | collections.abc.Sequence[str | pathlib.Path] | None,
) -> bool:
    """Return True if any Stage-2A checkpoint in ``ckpt_path`` sets ``use_stems48=True``."""
    return kind_planner_feature_flags(ckpt_path)["use_stems48"]


def kind_planner_requires_accomp_hpss48(
    ckpt_path: str | pathlib.Path | collections.abc.Sequence[str | pathlib.Path] | None,
) -> bool:
    """Return True if any Stage-2A checkpoint sets ``use_accomp_hpss48=True``."""
    return kind_planner_feature_flags(ckpt_path)["use_accomp_hpss48"]


def kind_planner_requires_spectral48_44k(
    ckpt_path: str | pathlib.Path | collections.abc.Sequence[str | pathlib.Path] | None,
) -> bool:
    """Return True if any Stage-2A checkpoint sets ``use_spectral48_44k=True``."""
    return kind_planner_feature_flags(ckpt_path)["use_spectral48_44k"]


def load_kind_planner(
    ckpt_path: str | pathlib.Path,
    device: str | torch.device = "cpu",
) -> BidirectionalNoteKindPlanner:
    """Load and cache a trained :class:`BidirectionalNoteKindPlanner` checkpoint."""
    dev = torch.device(device)
    resolved = pathlib.Path(ckpt_path).resolve()
    key = (str(resolved), _canonical_planner_device_key(dev))
    with _PLANNER_CACHE_LOCK:
        cached = _PLANNER_CACHE.get(key)
        if cached is not None:
            return cached
        ckpt = torch.load(resolved, map_location=dev, weights_only=True)
        cfg = KindPlannerConfig(**ckpt["model_cfg"])
        model = BidirectionalNoteKindPlanner(cfg).to(dev).eval()
        model.load_state_dict(ckpt["model_state_dict"])
        _PLANNER_CACHE[key] = model
        return model


def release_cached_kind_planners() -> int:
    """Drop cached Stage-2A kind-planner references and reclaim idle CUDA VRAM.

    Avoids mutating cached modules in-place with ``.to("cpu")`` so any
    concurrent caller holding a reference from :func:`load_kind_planner` can
    finish its active forward pass safely before GC reclaims the tensors.
    """
    with _PLANNER_CACHE_LOCK:
        if not _PLANNER_CACHE:
            return 0
        dev_keys = [dev_str for _path, dev_str in _PLANNER_CACHE]
        cleared = len(dev_keys)
        _PLANNER_CACHE.clear()
    cuda_devs = [
        torch.device(dev_str.lower())
        for dev_str in dev_keys
        if dev_str.lower().startswith("cuda")
    ]
    if cuda_devs:
        gc.collect()
        if torch.cuda.is_available():
            seen_indices: set[int | None] = set()
            for cdev in cuda_devs:
                if cdev.index in seen_indices:
                    continue
                seen_indices.add(cdev.index)
                if cdev.index is not None:
                    with torch.cuda.device(cdev):
                        torch.cuda.empty_cache()
                else:
                    torch.cuda.empty_cache()
    return cleared


def _validate_slot48_array(
    arr: np.ndarray,
    *,
    name: str,
    expected_channels: int,
    beat_grid: Any | None = None,
) -> np.ndarray:
    """Validate beat-grid-aligned ``(n_beats, 48, C)`` array shape and length."""
    a = np.asarray(arr)
    if a.ndim != 3 or int(a.shape[1]) != 48 or int(a.shape[2]) != expected_channels:
        raise ValueError(
            f"Expected beat_grid-aligned {name} shape (n_beats, 48, "
            f"{expected_channels}), got {a.shape!r}"
        )
    if beat_grid is not None:
        bt = getattr(beat_grid, "beat_times", None)
        if bt is not None and len(bt) > 0 and int(a.shape[0]) != int(len(bt)):
            raise ValueError(
                f"{name} n_beats ({int(a.shape[0])}) does not match "
                f"beat_grid.n_beats ({int(len(bt))}); pass beat_grid-aligned {name}."
            )
    return a


@torch.no_grad()
def _forward_chart_kind_outputs_full(
    ckpt_path: str | pathlib.Path,
    *,
    times_sec: np.ndarray,
    beats: np.ndarray,
    bpm: float,
    difficulty: str,
    meter: float,
    target_density: float,
    muq_arr: np.ndarray,
    device: str | torch.device | None = None,
    stems48: np.ndarray | None = None,
    accomp_hpss48: np.ndarray | None = None,
    spectral48_44k: np.ndarray | None = None,
    stems_beats: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, tuple[float, float] | None]:
    """Run one Stage-2A forward pass returning logits and optional chart rates."""
    t = np.asarray(times_sec, dtype=np.float64).reshape(-1)
    n = int(t.shape[0])
    if n == 0:
        return (
            np.zeros((0, N_ACTIVE_NOTE_KINDS), dtype=np.float32),
            np.zeros((0,), dtype=np.float32),
            np.zeros((0,), dtype=np.float32),
            None,
        )
    dev = (
        torch.device(device)
        if device is not None
        else torch.device("cuda" if torch.cuda.is_available() else "cpu")
    )
    model = load_kind_planner(ckpt_path, dev)

    b_arr = np.asarray(beats, dtype=np.float64).reshape(-1)
    rhythm = feat.build_step_rhythm_matrix(
        b_arr,
        t,
        muq_arr,
        difficulty=difficulty,
        meter=float(meter),
        bpm=float(bpm),
        density=float(target_density),
        drop_raw_meter=bool(model.cfg.drop_raw_meter),
        use_pack_invariant_rhythm=bool(model.cfg.use_pack_invariant_rhythm),
    )

    n_frames = int(muq_arr.shape[0])
    f_idx = np.clip(
        np.rint(t / float(s2_const.MEL_HOP_SEC)).astype(np.int64),
        0,
        max(0, n_frames - 1),
    )
    muq_feats = feat.extract_muq_unique_frames(muq_arr, f_idx)

    r_t = torch.from_numpy(rhythm)[None].to(dev)
    m_t = torch.from_numpy(muq_feats)[None].to(dev, dtype=r_t.dtype)
    sb = (
        np.asarray(stems_beats, dtype=np.float64).reshape(-1)
        if stems_beats is not None
        else b_arr
    )
    s_t: torch.Tensor | None = None
    if model.cfg.use_stems48 and stems48 is not None:
        st_arr = _validate_slot48_array(
            stems48, name="stems48", expected_channels=feat.STEMS48_44K_DIM
        )
        st_feats = feat.extract_stems48_step_features(st_arr, sb)
        s_t = torch.from_numpy(st_feats)[None].to(dev, dtype=r_t.dtype)
    h_t: torch.Tensor | None = None
    if model.cfg.use_accomp_hpss48 and accomp_hpss48 is not None:
        hp_arr = _validate_slot48_array(
            accomp_hpss48,
            name="accomp_hpss48",
            expected_channels=feat.ACCOMP_HPSS48_DIM,
        )
        hp_feats = feat.extract_accomp_hpss48_step_features(hp_arr, sb)
        h_t = torch.from_numpy(hp_feats)[None].to(dev, dtype=r_t.dtype)
    sp_t: torch.Tensor | None = None
    if model.cfg.use_spectral48_44k and spectral48_44k is not None:
        sp_arr = _validate_slot48_array(
            spectral48_44k,
            name="spectral48_44k",
            expected_channels=feat.SPECTRAL48_44K_DIM,
        )
        sp_feats = feat.extract_spectral48_44k_step_features(sp_arr, sb)
        sp_t = torch.from_numpy(sp_feats)[None].to(dev, dtype=r_t.dtype)

    valid = torch.ones((1, n), dtype=torch.bool, device=dev)
    out = model(r_t, m_t, valid_mask=valid, stems=s_t, accomp_hpss=h_t, spectral=sp_t)
    log_p4 = (
        fn.log_softmax(out["kind_logits"][0].float(), dim=-1)
        .cpu()
        .numpy()
        .astype(np.float32, copy=False)
    )
    logit_ha = (
        out["hold_active_logits"][0]
        .float()
        .cpu()
        .numpy()
        .astype(np.float32, copy=False)
    )
    logit_jmp = (
        out["is_jump_logits"][0].float().cpu().numpy().astype(np.float32, copy=False)
    )
    chart_rates: tuple[float, float] | None = None
    if "chart_rate_logits" in out:
        cr = torch.sigmoid(out["chart_rate_logits"][0].float()).cpu().numpy()
        chart_rates = (float(cr[0]), float(cr[1]))
    return log_p4, logit_ha, logit_jmp, chart_rates


@torch.no_grad()
def _forward_chart_kind_outputs(
    ckpt_path: str | pathlib.Path,
    *,
    times_sec: np.ndarray,
    beats: np.ndarray,
    bpm: float,
    difficulty: str,
    meter: float,
    target_density: float,
    muq_arr: np.ndarray,
    device: str | torch.device | None = None,
    stems48: np.ndarray | None = None,
    accomp_hpss48: np.ndarray | None = None,
    spectral48_44k: np.ndarray | None = None,
    stems_beats: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Run one Stage-2A forward pass and return ``(log_p_kind, logit_hold_active, logit_is_jump)``."""
    log_p4, logit_ha, logit_jmp, _ = _forward_chart_kind_outputs_full(
        ckpt_path,
        times_sec=times_sec,
        beats=beats,
        bpm=bpm,
        difficulty=difficulty,
        meter=meter,
        target_density=target_density,
        muq_arr=muq_arr,
        device=device,
        stems48=stems48,
        accomp_hpss48=accomp_hpss48,
        spectral48_44k=spectral48_44k,
        stems_beats=stems_beats,
    )
    return log_p4, logit_ha, logit_jmp


def pack_stage2a_posteriors(
    log_p_kind: np.ndarray,
    logit_hold_active: np.ndarray,
) -> np.ndarray:
    """Pack ``(log_p_kind, logit_hold_active)`` into ``(N, 5)`` float32 posteriors."""
    lp = np.asarray(log_p_kind, dtype=np.float32).reshape(-1, N_ACTIVE_NOTE_KINDS)
    ha = np.asarray(logit_hold_active, dtype=np.float32).reshape(-1, 1)
    if lp.shape[0] != ha.shape[0]:
        raise ValueError(
            f"log_p_kind length ({lp.shape[0]}) must match logit_hold_active ({ha.shape[0]})"
        )
    return np.concatenate([lp, ha], axis=-1).astype(np.float32, copy=False)


@torch.no_grad()
def predict_chart_kind_priors_and_posteriors(
    ckpt_path: str | pathlib.Path | collections.abc.Sequence[str | pathlib.Path],
    *,
    times_sec: np.ndarray,
    beat_grid: Any,
    audio_path: str | pathlib.Path,
    difficulty: str,
    meter: float,
    target_density: float,
    device: str | torch.device | None = None,
    stems48: np.ndarray | None = None,
    accomp_hpss48: np.ndarray | None = None,
    spectral48_44k: np.ndarray | None = None,
    song_muq: np.ndarray | None = None,
    weights: collections.abc.Sequence[float] | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Predict ``(p_hs, p_he, p_jump, posteriors_5d)`` for one or more Stage-2A models.

    Uses only wall-clock 100 Hz ``.muq.npy`` (preloaded ``song_muq`` or sibling file)
    plus ``beat_grid``-derived beats/BPM. When any checkpoint requires ``stems48``,
    ``accomp_hpss48``, or ``spectral48_44k``, callers must pass beat-grid-aligned
    arrays explicitly (never silently reading GT-grid disk caches).

    When multiple checkpoints are passed, runs each member sequentially sharing
    ``muq_arr`` and blends predictions in probability space using normalized
    ``weights``. Single-model calls take the bit-exact unblended fast path.

    ``posteriors_5d`` has shape ``(N, 5)`` containing
    ``[log_p_tap, log_p_jump, log_p_hs, log_p_he, logit_hold_active]``.
    """
    paths, norm_weights = _resolve_ckpt_paths_arg(ckpt_path, weights)
    if not paths:
        raise ValueError("ckpt_path must specify at least one Stage-2A checkpoint")
    t = np.asarray(times_sec, dtype=np.float64).reshape(-1)
    n = int(t.shape[0])
    if n == 0:
        empty = np.zeros((0,), dtype=np.float32)
        return (
            empty,
            empty,
            empty,
            np.zeros((0, STAGE2A_POSTERIOR_DIM), dtype=np.float32),
        )

    dev = (
        torch.device(device)
        if device is not None
        else torch.device("cuda" if torch.cuda.is_available() else "cpu")
    )
    models = [load_kind_planner(p, dev) for p in paths]
    need_stems48 = any(bool(m.cfg.use_stems48) for m in models)
    need_accomp_hpss48 = any(bool(m.cfg.use_accomp_hpss48) for m in models)
    need_spectral48_44k = any(bool(m.cfg.use_spectral48_44k) for m in models)
    if need_stems48 and stems48 is None:
        raise ValueError(
            "KindPlanner checkpoint requires stems48; pass beat_grid-aligned stems48 explicitly "
            "(never load GT-grid .stems48_44k.npy during live E2E)."
        )
    if need_accomp_hpss48 and accomp_hpss48 is None:
        raise ValueError(
            "KindPlanner checkpoint requires accomp_hpss48; pass beat_grid-aligned "
            "accomp_hpss48 explicitly (never load GT-grid .accomp_hpss48.npy during live E2E)."
        )
    if need_spectral48_44k and spectral48_44k is None:
        raise ValueError(
            "KindPlanner checkpoint requires spectral48_44k; pass beat_grid-aligned "
            "spectral48_44k explicitly (never load GT-grid .spectral48_44k.npy during live E2E)."
        )

    beats = np.asarray(beat_grid.times_to_beats(t), dtype=np.float64)
    bpm = float(beat_grid.bpm)
    if song_muq is None:
        muq_path = feat.resolve_muq_path(audio_path)
        if muq_path is None:
            raise FileNotFoundError(f"Missing .muq.npy for {audio_path}")
        muq_arr: np.ndarray = np.load(muq_path)
    else:
        muq_arr = (
            np.asarray(song_muq, dtype=np.float32).mean(axis=1)
            if song_muq.ndim == 3
            else song_muq
        )

    stems_beats = beats
    any_slot48 = (
        (need_stems48 and stems48 is not None)
        or (need_accomp_hpss48 and accomp_hpss48 is not None)
        or (need_spectral48_44k and spectral48_44k is not None)
    )
    if need_stems48 and stems48 is not None:
        _validate_slot48_array(
            stems48,
            name="stems48",
            expected_channels=feat.STEMS48_44K_DIM,
            beat_grid=beat_grid,
        )
    if need_accomp_hpss48 and accomp_hpss48 is not None:
        _validate_slot48_array(
            accomp_hpss48,
            name="accomp_hpss48",
            expected_channels=feat.ACCOMP_HPSS48_DIM,
            beat_grid=beat_grid,
        )
    if need_spectral48_44k and spectral48_44k is not None:
        _validate_slot48_array(
            spectral48_44k,
            name="spectral48_44k",
            expected_channels=feat.SPECTRAL48_44K_DIM,
            beat_grid=beat_grid,
        )
    if any_slot48:
        bt = getattr(beat_grid, "beat_times", None)
        if bt is not None and len(bt) > 0:
            # slot48 row 0 starts at beat_times[0], whereas times_to_beats() anchors beat 0 at downbeat[0]
            stems_beats = np.asarray(
                beat_grid.times_to_beats(t, anchor_time_sec=float(bt[0])),
                dtype=np.float64,
            )

    if len(paths) == 1:
        log_p4, logit_ha, logit_jmp = _forward_chart_kind_outputs(
            paths[0],
            times_sec=t,
            beats=beats,
            bpm=bpm,
            difficulty=difficulty,
            meter=meter,
            target_density=target_density,
            muq_arr=muq_arr,
            device=dev,
            stems48=stems48,
            accomp_hpss48=accomp_hpss48,
            spectral48_44k=spectral48_44k,
            stems_beats=stems_beats,
        )
        p4 = np.exp(log_p4).astype(np.float32, copy=False)
        p_jmp = _sigmoid_f64(logit_jmp).astype(np.float32)
        posteriors = pack_stage2a_posteriors(log_p4, logit_ha)
        return p4[:, 2], p4[:, 3], p_jmp, posteriors

    member_outputs = [
        _forward_chart_kind_outputs_full(
            p_m,
            times_sec=t,
            beats=beats,
            bpm=bpm,
            difficulty=difficulty,
            meter=meter,
            target_density=target_density,
            muq_arr=muq_arr,
            device=dev,
            stems48=stems48,
            accomp_hpss48=accomp_hpss48,
            spectral48_44k=spectral48_44k,
            stems_beats=stems_beats,
        )
        for p_m in paths
    ]
    p_hs, p_he, p_jmp, posteriors, _ = _blend_kind_planner_outputs(
        member_outputs, norm_weights
    )
    return p_hs, p_he, p_jmp, posteriors


@torch.no_grad()
def predict_chart_kind_posteriors(
    ckpt_path: str | pathlib.Path | collections.abc.Sequence[str | pathlib.Path],
    *,
    times_sec: np.ndarray,
    beat_grid: Any,
    audio_path: str | pathlib.Path,
    difficulty: str,
    meter: float,
    target_density: float,
    device: str | torch.device | None = None,
    stems48: np.ndarray | None = None,
    accomp_hpss48: np.ndarray | None = None,
    spectral48_44k: np.ndarray | None = None,
    song_muq: np.ndarray | None = None,
    weights: collections.abc.Sequence[float] | None = None,
) -> np.ndarray:
    """Predict leak-free ``(N, 5)`` ``[log_p_kind(4), logit_hold_active]`` posteriors."""
    _, _, _, posteriors = predict_chart_kind_priors_and_posteriors(
        ckpt_path,
        times_sec=times_sec,
        beat_grid=beat_grid,
        audio_path=audio_path,
        difficulty=difficulty,
        meter=meter,
        target_density=target_density,
        device=device,
        stems48=stems48,
        accomp_hpss48=accomp_hpss48,
        spectral48_44k=spectral48_44k,
        song_muq=song_muq,
        weights=weights,
    )
    return posteriors


@torch.no_grad()
def predict_chart_kind_posteriors_for_gt_chart(
    ckpt_path: str | pathlib.Path | collections.abc.Sequence[str | pathlib.Path],
    *,
    times_sec: np.ndarray,
    beats: np.ndarray,
    bpm: float,
    audio_path: str | pathlib.Path,
    difficulty: str,
    meter: float,
    target_density: float,
    device: str | torch.device | None = None,
    song_muq: np.ndarray | None = None,
    stems48: np.ndarray | None = None,
    accomp_hpss48: np.ndarray | None = None,
    spectral48_44k: np.ndarray | None = None,
    weights: collections.abc.Sequence[float] | None = None,
) -> np.ndarray:
    """Predict offline GT-grid ``(N, 5)`` ``[log_p_kind(4), logit_hold_active]`` posteriors.

    Intended strictly for offline GT-grid Stage-2 validation/MetaStacker training where
    charts carry GT ``beats`` aligned with sibling sidecar caches.
    """
    paths, norm_weights = _resolve_ckpt_paths_arg(ckpt_path, weights)
    if not paths:
        raise ValueError("ckpt_path must specify at least one Stage-2A checkpoint")
    dev = (
        torch.device(device)
        if device is not None
        else torch.device("cuda" if torch.cuda.is_available() else "cpu")
    )
    models = [load_kind_planner(p, dev) for p in paths]
    if song_muq is None:
        muq_path = feat.resolve_muq_path(audio_path)
        if muq_path is None:
            raise FileNotFoundError(f"Missing .muq.npy for {audio_path}")
        muq_arr: np.ndarray = np.load(muq_path)
    else:
        muq_arr = (
            np.asarray(song_muq, dtype=np.float32).mean(axis=1)
            if song_muq.ndim == 3
            else song_muq
        )
    eff_stems = stems48
    if any(bool(m.cfg.use_stems48) for m in models) and eff_stems is None:
        stems_path = feat.resolve_stems48_44k_path(audio_path)
        if stems_path is None:
            raise FileNotFoundError(f"Missing .stems48_44k.npy for {audio_path}")
        eff_stems = np.load(stems_path, mmap_mode="r")
    eff_hpss = accomp_hpss48
    if any(bool(m.cfg.use_accomp_hpss48) for m in models) and eff_hpss is None:
        hpss_path = feat.resolve_accomp_hpss48_path(audio_path)
        if hpss_path is None:
            raise FileNotFoundError(f"Missing .accomp_hpss48.npy for {audio_path}")
        eff_hpss = np.load(hpss_path, mmap_mode="r")
    eff_spec = spectral48_44k
    if any(bool(m.cfg.use_spectral48_44k) for m in models) and eff_spec is None:
        spec_path = feat.resolve_spectral48_44k_path(audio_path)
        if spec_path is None:
            raise FileNotFoundError(f"Missing .spectral48_44k.npy for {audio_path}")
        eff_spec = np.load(spec_path, mmap_mode="r")
    if len(paths) == 1:
        log_p4, logit_ha, _ = _forward_chart_kind_outputs(
            paths[0],
            times_sec=times_sec,
            beats=beats,
            bpm=bpm,
            difficulty=difficulty,
            meter=meter,
            target_density=target_density,
            muq_arr=muq_arr,
            device=dev,
            stems48=eff_stems,
            accomp_hpss48=eff_hpss,
            spectral48_44k=eff_spec,
            stems_beats=beats,
        )
        return pack_stage2a_posteriors(log_p4, logit_ha)
    member_outputs = [
        _forward_chart_kind_outputs_full(
            p_m,
            times_sec=times_sec,
            beats=beats,
            bpm=bpm,
            difficulty=difficulty,
            meter=meter,
            target_density=target_density,
            muq_arr=muq_arr,
            device=dev,
            stems48=eff_stems,
            accomp_hpss48=eff_hpss,
            spectral48_44k=eff_spec,
            stems_beats=beats,
        )
        for p_m in paths
    ]
    _, _, _, posteriors, _ = _blend_kind_planner_outputs(member_outputs, norm_weights)
    return posteriors


@torch.no_grad()
def predict_chart_kind_priors(
    ckpt_path: str | pathlib.Path | collections.abc.Sequence[str | pathlib.Path],
    *,
    times_sec: np.ndarray,
    beat_grid: Any,
    audio_path: str | pathlib.Path,
    difficulty: str,
    meter: float,
    target_density: float,
    device: str | torch.device | None = None,
    stems48: np.ndarray | None = None,
    accomp_hpss48: np.ndarray | None = None,
    spectral48_44k: np.ndarray | None = None,
    song_muq: np.ndarray | None = None,
    weights: collections.abc.Sequence[float] | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Predict leak-free ``(p_hold_start, p_hold_end, p_jump)`` for one chart's onsets.

    Uses only wall-clock 100 Hz ``.muq.npy`` (preloaded ``song_muq`` or sibling file)
    plus ``beat_grid``-derived beats/BPM. When any checkpoint requires ``stems48``,
    ``accomp_hpss48``, or ``spectral48_44k``, callers must pass beat-grid-aligned
    arrays explicitly (never silently reading GT-grid disk caches).
    """
    p_hs, p_he, p_jmp, _ = predict_chart_kind_priors_and_posteriors(
        ckpt_path,
        times_sec=times_sec,
        beat_grid=beat_grid,
        audio_path=audio_path,
        difficulty=difficulty,
        meter=meter,
        target_density=target_density,
        device=device,
        stems48=stems48,
        accomp_hpss48=accomp_hpss48,
        spectral48_44k=spectral48_44k,
        song_muq=song_muq,
        weights=weights,
    )
    return p_hs, p_he, p_jmp


_UNPATCHED_PREDICT_CHART_KIND = predict_chart_kind_priors_and_posteriors
