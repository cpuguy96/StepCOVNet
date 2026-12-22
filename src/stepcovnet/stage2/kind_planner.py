"""Stage-2A Bidirectional Full-Song Note-Kind Planner & Viterbi Legal Span Decoder."""

from __future__ import annotations

import dataclasses
import pathlib
from typing import Any

import numpy as np
import torch
from torch import nn
from torch.nn import functional as fn

from stepcovnet.stage2 import constants as s2_const
from stepcovnet.stage2 import kind_planner_features as feat

N_ACTIVE_NOTE_KINDS = 4  # 0=single_tap, 1=jump_or_hand, 2=hold_start, 3=hold_end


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
    causal: bool = False
    rhythm_dim: int = feat.RHYTHM_FEATURE_DIM
    muq_dim: int = feat.MUQ_POOLED_DIM
    stems_dim: int = feat.STEMS_POOLED_DIM


def _apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """Apply rotary positional embeddings to ``x`` of shape ``(B, H, T, D)``."""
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
        attn_mask: torch.Tensor | None,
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

        self.in_norm = nn.LayerNorm(d)
        self.in_drop = nn.Dropout(cfg.dropout)
        self.rope = _RotaryEmbedding(d // cfg.n_heads)
        self.blocks = nn.ModuleList(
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
        self.final_norm = nn.LayerNorm(d)
        self.kind_head = nn.Linear(d, N_ACTIVE_NOTE_KINDS)
        self.hold_active_head = nn.Linear(d, 1)
        self.is_jump_head = nn.Linear(d, 1)

    def forward(
        self,
        rhythm: torch.Tensor,
        muq: torch.Tensor,
        *,
        valid_mask: torch.Tensor,
        stems: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        """Forward pass over padded full-song sequences ``(B, T, ...)``.

        Args:
            rhythm: ``(B, T, rhythm_dim)`` float tensor.
            muq: ``(B, T, muq_dim)`` float tensor.
            valid_mask: ``(B, T)`` bool tensor (True for real steps, False for pad).
            stems: Optional ``(B, T, stems_dim)`` float tensor when ``use_stems48=True``.

        Returns:
            Dict with ``kind_logits (B, T, 4)``, ``hold_active_logits (B, T)``,
            and ``is_jump_logits (B, T)``.
        """
        x = self.rhythm_proj(rhythm) + self.muq_proj(muq)
        if self.stems_proj is not None:
            if stems is None:
                raise ValueError("stems tensor is required when use_stems48=True")
            x = x + self.stems_proj(stems)

        mask_f = valid_mask.to(x.dtype)
        x = self.in_drop(self.in_norm(x)) * mask_f.unsqueeze(-1)

        seq_len = int(x.shape[1])
        cos, sin = self.rope(seq_len, x.device, x.dtype)
        # Always pass key padding mask directly (no host sync / dynamo graph break)
        attn_mask = valid_mask[:, None, None, :]
        if self.cfg.causal:
            causal_tri = torch.ones(
                (seq_len, seq_len), device=x.device, dtype=torch.bool
            ).tril()
            attn_mask = attn_mask & causal_tri[None, None, :, :]

        for block in self.blocks:
            x = block(x, valid_mask=mask_f, attn_mask=attn_mask, cos=cos, sin=sin)

        h = self.final_norm(x)
        return {
            "kind_logits": self.kind_head(h),
            "hold_active_logits": self.hold_active_head(h).squeeze(-1),
            "is_jump_logits": self.is_jump_head(h).squeeze(-1),
        }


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


_PLANNER_CACHE: dict[tuple[str, str], BidirectionalNoteKindPlanner] = {}
_PLANNER_USES_STEMS48_CACHE: dict[tuple[str, int, int], bool] = {}


def kind_planner_requires_stems48(
    ckpt_path: str | pathlib.Path | None,
) -> bool:
    """Return True if ``ckpt_path`` is a Stage-2A checkpoint with ``use_stems48=True``."""
    if not ckpt_path:
        return False
    resolved = pathlib.Path(ckpt_path).resolve()
    stat = resolved.stat()
    meta_key = (str(resolved), int(stat.st_mtime_ns), int(stat.st_size))
    cached_flag = _PLANNER_USES_STEMS48_CACHE.get(meta_key)
    if cached_flag is not None:
        return cached_flag
    ckpt = torch.load(resolved, map_location="cpu", weights_only=True)
    flag = bool(ckpt.get("model_cfg", {}).get("use_stems48", False))
    _PLANNER_USES_STEMS48_CACHE[meta_key] = flag
    return flag


def load_kind_planner(
    ckpt_path: str | pathlib.Path,
    device: str | torch.device = "cpu",
) -> BidirectionalNoteKindPlanner:
    """Load and cache a trained :class:`BidirectionalNoteKindPlanner` checkpoint."""
    dev = torch.device(device)
    key = (str(pathlib.Path(ckpt_path).resolve()), str(dev))
    cached = _PLANNER_CACHE.get(key)
    if cached is not None:
        return cached
    ckpt = torch.load(ckpt_path, map_location=dev, weights_only=True)
    cfg = KindPlannerConfig(**ckpt["model_cfg"])
    model = BidirectionalNoteKindPlanner(cfg).to(dev).eval()
    model.load_state_dict(ckpt["model_state_dict"])
    _PLANNER_CACHE[key] = model
    return model


@torch.no_grad()
def predict_chart_kind_priors(
    ckpt_path: str | pathlib.Path,
    *,
    times_sec: np.ndarray,
    beat_grid: Any,
    audio_path: str | pathlib.Path,
    difficulty: str,
    meter: float,
    target_density: float,
    device: str | torch.device | None = None,
    stems48: np.ndarray | None = None,
    song_muq: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Predict leak-free ``(p_hold_start, p_hold_end, p_jump)`` for one chart's onsets.

    Uses only wall-clock 100 Hz ``.muq.npy`` (preloaded ``song_muq`` or sibling file)
    plus ``beat_grid``-derived beats/BPM. When the checkpoint requires ``stems48``,
    callers must pass a ``beat_grid``-aligned ``stems48`` array explicitly (never
    silently reading GT-grid disk caches).
    """
    t = np.asarray(times_sec, dtype=np.float64).reshape(-1)
    n = int(t.shape[0])
    if n == 0:
        empty = np.zeros((0,), dtype=np.float32)
        return empty, empty, empty

    dev = (
        torch.device(device)
        if device is not None
        else torch.device("cuda" if torch.cuda.is_available() else "cpu")
    )
    model = load_kind_planner(ckpt_path, dev)
    if model.cfg.use_stems48 and stems48 is None:
        raise ValueError(
            "KindPlanner checkpoint requires stems48; pass beat_grid-aligned stems48 explicitly "
            "(never load GT-grid .stems48_44k.npy during live E2E)."
        )

    beats = np.asarray(beat_grid.times_to_beats(t), dtype=np.float64)
    bpm = float(beat_grid.bpm)
    if song_muq is None:
        muq_path = feat.resolve_muq_path(audio_path)
        if muq_path is None:
            raise FileNotFoundError(f"Missing .muq.npy for {audio_path}")
        muq_arr: np.ndarray = np.load(muq_path, mmap_mode="r")
    else:
        muq_arr = (
            np.asarray(song_muq, dtype=np.float32).mean(axis=1)
            if song_muq.ndim == 3
            else song_muq
        )

    base_r = feat.extract_rhythm_features(
        beats,
        t,
        difficulty=difficulty,
        meter=float(meter),
        bpm=bpm,
        density=float(target_density),
    )
    sus_r = feat.extract_muq_sustain_scalars(muq_arr, t)
    rhythm = np.concatenate([base_r, sus_r], axis=1)

    n_frames = int(muq_arr.shape[0])
    f_idx = np.clip(
        np.rint(t / float(s2_const.MEL_HOP_SEC)).astype(np.int64),
        0,
        max(0, n_frames - 1),
    )
    muq_feats = feat.extract_muq_unique_frames(muq_arr, f_idx)

    r_t = torch.from_numpy(rhythm)[None].to(dev)
    m_t = torch.from_numpy(muq_feats)[None].to(dev, dtype=r_t.dtype)
    s_t: torch.Tensor | None = None
    if model.cfg.use_stems48 and stems48 is not None:
        st_arr = np.asarray(stems48)
        if (
            st_arr.ndim != 3
            or int(st_arr.shape[1]) != 48
            or int(st_arr.shape[2]) != feat.STEMS48_44K_DIM
        ):
            raise ValueError(
                f"Expected beat_grid-aligned stems48 shape (n_beats, 48, "
                f"{feat.STEMS48_44K_DIM}), got {st_arr.shape!r}"
            )
        bt = getattr(beat_grid, "beat_times", None)
        if bt is not None and len(bt) > 0:
            if int(st_arr.shape[0]) != int(len(bt)):
                raise ValueError(
                    f"stems48 n_beats ({int(st_arr.shape[0])}) does not match "
                    f"beat_grid.n_beats ({int(len(bt))}); pass beat_grid-aligned stems48."
                )
            # stems48 row 0 starts at beat_times[0], whereas times_to_beats() anchors beat 0 at downbeat[0]
            stems_beats = np.asarray(
                beat_grid.times_to_beats(t, anchor_time_sec=float(bt[0])),
                dtype=np.float64,
            )
        else:
            stems_beats = beats
        st_feats = feat.extract_stems48_step_features(st_arr, stems_beats)
        s_t = torch.from_numpy(st_feats)[None].to(dev, dtype=r_t.dtype)

    valid = torch.ones((1, n), dtype=torch.bool, device=dev)
    out = model(r_t, m_t, valid_mask=valid, stems=s_t)
    p4 = torch.softmax(out["kind_logits"][0].float(), dim=-1).cpu().numpy()
    p_jmp = torch.sigmoid(out["is_jump_logits"][0].float()).cpu().numpy()
    return (
        p4[:, 2].astype(np.float32, copy=False),
        p4[:, 3].astype(np.float32, copy=False),
        p_jmp.astype(np.float32, copy=False),
    )
