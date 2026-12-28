"""Monotone context-conditioned Stage-1 onset ensemble combiner.

Replaces flat linear probability averaging with a strictly monotone bounded
power-mean combiner trained on General ID via 5-fold song-grouped CV:
  - Strict monotonicity in active member probs ``p_m`` for fixed ``ctx`` on
    ``max_{w_m > 0}(p_m) >= 0.08`` (and exact identity ``p_lin`` on
    ``<= 0.02`` or ``audio_nonzero=False``): positive logit slopes, simplex
    weights, bounded power means (arithmetic, soft-OR, gentle soft-AND).
  - Zero-audio silence safety: C^1 smoothstep gate on ``[0.02, 0.08]`` (0 when
    ``p_max_active <= 0.02`` or ``audio_nonzero=False``) restores exact
    ``p_lin`` wherever ``gate == 0.0`` so ``sil_fp == 0`` holds mathematically.
  - Zero extra audio/stem I/O: context uses only slot grid, density, BPM, bar
    phase, and local neighborhood of the linear ensemble probability grid.
"""

from __future__ import annotations

import collections.abc
import dataclasses
import math
import pathlib
from typing import Any

import numpy as np
import torch
from torch import nn
from torch.nn import functional as nn_func

from stepcovnet import runtime

__all__ = [
    "CHECKPOINT_FORMAT",
    "DEFAULT_DROPOUT",
    "DEFAULT_HIDDEN_DIM",
    "SILENCE_GATE_HARD_FLOOR",
    "PowerMonotoneCombiner",
    "Stage1EnsembleCombiner",
    "build_combiner_features",
    "expected_combiner_ctx_dim",
    "load_stage1_combiner",
    "save_stage1_combiner",
    "validate_combiner_for_member_count",
]

CHECKPOINT_FORMAT: str = "stepcovnet_stage1_combiner_v1"
DEFAULT_HIDDEN_DIM: int = 24
DEFAULT_DROPOUT: float = 0.20
SILENCE_GATE_HARD_FLOOR: float = 0.02
_BASE_CTX_DIM: int = 11
_NBR_CTX_DIM: int = 10
_B2_CTX_DIM: int = 4
_SILENCE_GATE_RAMP_WIDTH: float = 0.06
_PROB_EPS: float = 1e-4
_POWER_SUM_MIN: float = 1e-12
_SOFTPLUS_UNIT_OFFSET: float = 0.54132485  # log(exp(1) - 1)


def expected_combiner_ctx_dim(*, include_nbr: bool, include_b2: bool) -> int:
    """Return expected context feature width for ``(include_nbr, include_b2)``."""
    if include_b2 and not include_nbr:
        raise ValueError("include_b2=True requires include_nbr=True")
    return (
        _BASE_CTX_DIM
        + (_NBR_CTX_DIM if include_nbr else 0)
        + (_B2_CTX_DIM if include_b2 else 0)
    )


def _validate_member_weights(
    weights: collections.abc.Sequence[float] | np.ndarray,
    n_members: int,
    *,
    label: str = "weights",
) -> np.ndarray:
    """Validate and normalize finite non-negative member weights."""
    w_arr = np.asarray(weights, dtype=np.float64).reshape(-1)
    if w_arr.size != int(n_members):
        raise ValueError(
            f"{label} length {w_arr.size} does not match member count {n_members}"
        )
    if not np.all(np.isfinite(w_arr)):
        raise ValueError(f"{label} must contain only finite values")
    if np.any(w_arr < 0.0):
        raise ValueError(f"{label} must be non-negative")
    w_sum = float(w_arr.sum())
    if not math.isfinite(w_sum) or w_sum <= 0.0:
        raise ValueError(f"{label} must have positive finite sum, got {w_sum!r}")
    return (w_arr / w_sum).astype(np.float32)


def _logit_np(probs: np.ndarray, eps: float = _PROB_EPS) -> np.ndarray:
    """Compute numerically stable elementwise logit on probabilities."""
    clipped = np.clip(probs, eps, 1.0 - eps)
    return np.log(clipped / (1.0 - clipped))


class PowerMonotoneCombiner(nn.Module):
    """Compact context-conditioned strictly monotone power-mean combiner.

    Attributes:
        n_members: Expected number of Stage-1 ensemble members.
        ctx_dim: Dimensionality of per-slot context features.
        hidden: Hidden width of the context modulation MLP.
        dropout: Dropout probability inside the context MLP.
    """

    c_mu: torch.Tensor
    c_sd: torch.Tensor

    def __init__(
        self,
        n_members: int,
        ctx_dim: int,
        *,
        hidden: int = DEFAULT_HIDDEN_DIM,
        dropout: float = DEFAULT_DROPOUT,
    ) -> None:
        super().__init__()
        if n_members < 2:
            raise ValueError(f"n_members must be >= 2, got {n_members}")
        if ctx_dim < 1:
            raise ValueError(f"ctx_dim must be >= 1, got {ctx_dim}")
        if hidden != 0 and hidden < 4:
            raise ValueError(f"hidden must be 0 (global-only) or >= 4, got {hidden}")
        if not math.isfinite(float(dropout)) or not (0.0 <= float(dropout) < 1.0):
            raise ValueError(
                f"dropout must be finite and in [0.0, 1.0), got {dropout!r}"
            )
        self.n_members = int(n_members)
        self.ctx_dim = int(ctx_dim)
        self.hidden = int(hidden)
        self.dropout = float(dropout)

        self.register_buffer("c_mu", torch.zeros(self.ctx_dim, dtype=torch.float32))
        self.register_buffer("c_sd", torch.ones(self.ctx_dim, dtype=torch.float32))

        self.log_slope_m = nn.Parameter(torch.zeros(self.n_members))
        self.bias_m = nn.Parameter(torch.zeros(self.n_members))
        self.w_logits = nn.Parameter(torch.zeros(self.n_members))
        self.mix_logits = nn.Parameter(torch.tensor([1.0, 0.0, 0.0]))
        self.raw_gam_hi = nn.Parameter(torch.tensor(0.0))
        self.raw_gam_lo = nn.Parameter(torch.tensor(0.0))
        self.raw_out_scale = nn.Parameter(torch.tensor(_SOFTPLUS_UNIT_OFFSET))
        self.out_bias = nn.Parameter(torch.tensor(0.0))

        out_h = self.n_members + 3 + 2 + 1 + 1
        self.ctx_net: nn.Sequential | None
        if self.hidden > 0:
            self.ctx_net = nn.Sequential(
                nn.Linear(self.ctx_dim, self.hidden),
                nn.LayerNorm(self.hidden),
                nn.GELU(),
                nn.Dropout(self.dropout),
                nn.Linear(self.hidden, out_h),
            )
            last = self.ctx_net[-1]
            assert isinstance(last, nn.Linear)
            nn.init.zeros_(last.weight)
            nn.init.zeros_(last.bias)
        else:
            self.ctx_net = None

    def forward(
        self,
        member_probs: torch.Tensor,
        ctx: torch.Tensor,
        base_weights: torch.Tensor,
        base_logit: torch.Tensor,
        gate: torch.Tensor,
    ) -> torch.Tensor:
        """Compute gated combined onset logits ``(N,)`` for ``N`` valid slots."""
        m_cnt = self.n_members
        n_rows = int(member_probs.shape[0])
        if self.ctx_net is not None:
            h = self.ctx_net((ctx - self.c_mu) / self.c_sd.clamp_min(1e-6))
            dw = 0.7 * torch.tanh(h[:, :m_cnt])
            dmix = 1.0 * torch.tanh(h[:, m_cnt : m_cnt + 3])
            dg_hi = 0.6 * torch.tanh(h[:, m_cnt + 3])
            dg_lo = 0.6 * torch.tanh(h[:, m_cnt + 4])
            dscale = 0.4 * torch.tanh(h[:, m_cnt + 5])
            dbias = 0.8 * torch.tanh(h[:, m_cnt + 6])
        else:
            z0 = member_probs.new_zeros((n_rows,))
            dw = member_probs.new_zeros((n_rows, m_cnt))
            dmix = member_probs.new_zeros((n_rows, 3))
            dg_hi = dg_lo = dscale = dbias = z0

        p_c = member_probs.clamp(_PROB_EPS, 1.0 - _PROB_EPS)
        z_m = torch.log(p_c / (1.0 - p_c))
        slope_m = nn_func.softplus(self.log_slope_m + _SOFTPLUS_UNIT_OFFSET).clamp(
            0.4, 2.5
        )
        p_cal = torch.sigmoid(slope_m[None, :] * z_m + self.bias_m[None, :]).clamp(
            _PROB_EPS, 1.0 - _PROB_EPS
        )

        active_mask = base_weights > 0.0
        log_bw = torch.log(base_weights.clamp_min(_POWER_SUM_MIN))
        raw_w_logits = (log_bw[None, :] + self.w_logits[None, :] + dw).masked_fill(
            ~active_mask[None, :], -1e9
        )
        w = torch.softmax(raw_w_logits, dim=-1) * active_mask[None, :].to(
            member_probs.dtype
        )
        w = w / w.sum(dim=-1, keepdim=True).clamp_min(_POWER_SUM_MIN)

        p_lin = (w * p_cal).sum(dim=-1).clamp(_PROB_EPS, 1.0 - _PROB_EPS)
        gam_hi = 1.1 + 1.9 * torch.sigmoid(self.raw_gam_hi + dg_hi)
        gam_lo = 0.4 + 0.55 * torch.sigmoid(self.raw_gam_lo + dg_lo)
        p_hi = torch.pow(
            (w * torch.pow(p_cal, gam_hi[:, None]))
            .sum(dim=-1)
            .clamp_min(_POWER_SUM_MIN),
            1.0 / gam_hi,
        ).clamp(_PROB_EPS, 1.0 - _PROB_EPS)
        p_lo = torch.pow(
            (w * torch.pow(p_cal, gam_lo[:, None]))
            .sum(dim=-1)
            .clamp_min(_POWER_SUM_MIN),
            1.0 / gam_lo,
        ).clamp(_PROB_EPS, 1.0 - _PROB_EPS)

        mix = torch.softmax(self.mix_logits[None, :] + dmix, dim=-1)
        p_comb = (mix[:, 0] * p_lin + mix[:, 1] * p_hi + mix[:, 2] * p_lo).clamp(
            _PROB_EPS, 1.0 - _PROB_EPS
        )
        z_comb = torch.log(p_comb / (1.0 - p_comb))

        out_scale = nn_func.softplus(self.raw_out_scale + dscale).clamp(0.5, 2.0)
        z_out = out_scale * z_comb + self.out_bias + dbias
        return base_logit + gate * (z_out - base_logit)


def build_combiner_features(
    member_probs: np.ndarray,
    weights: np.ndarray,
    *,
    allowed_slots: collections.abc.Collection[int] | None,
    target_density: float,
    bpm: float,
    intro_b0: int = 0,
    include_nbr: bool = True,
    include_b2: bool = True,
    audio_nonzero: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Build per-slot ``(mp_valid, ctx, base_logit, gate, coords, p_lin)`` arrays."""
    ctx_dim = expected_combiner_ctx_dim(
        include_nbr=bool(include_nbr), include_b2=bool(include_b2)
    )
    mp = np.nan_to_num(
        np.asarray(member_probs, dtype=np.float32), nan=0.0, posinf=1.0, neginf=0.0
    )
    if mp.ndim != 3:
        raise ValueError(f"Expected 3-D member_probs (M, B, S), got shape {mp.shape}")
    mp = np.clip(mp, 0.0, 1.0)
    m_cnt, n_beats, n_slots = mp.shape
    w_unit = _validate_member_weights(weights, m_cnt, label="weights")
    w_norm = w_unit[:, None, None]

    p_lin = np.sum(mp * w_norm, axis=0).astype(np.float32)
    z_lin = _logit_np(p_lin).astype(np.float32)
    p_max = np.max(mp[w_unit > 0.0], axis=0)
    ramp = np.clip(
        (p_max - SILENCE_GATE_HARD_FLOOR) / _SILENCE_GATE_RAMP_WIDTH,
        0.0,
        1.0,
    )
    gate_grid = (ramp * ramp * (3.0 - 2.0 * ramp)).astype(np.float32)
    if audio_nonzero is not None and n_beats > 0:
        nz = np.asarray(audio_nonzero, dtype=bool).reshape(-1)
        if nz.size < n_beats:
            raise ValueError(
                f"audio_nonzero length {nz.size} is shorter than n_beats {n_beats}"
            )
        gate_grid[~nz[:n_beats], :] = 0.0

    al_mask = np.zeros(n_slots, dtype=bool)
    if allowed_slots is not None:
        for slot in allowed_slots:
            si_val = int(slot)
            if 0 <= si_val < n_slots:
                al_mask[si_val] = True
    else:
        al_mask[:] = True

    b0 = max(0, min(int(intro_b0), n_beats))
    valid_mask = np.zeros((n_beats, n_slots), dtype=bool)
    if b0 < n_beats:
        valid_mask[b0:, al_mask] = True
    coords = np.argwhere(valid_mask).astype(np.int32)
    if coords.shape[0] == 0:
        empty = np.zeros((0,), dtype=np.float32)
        return (
            np.zeros((0, m_cnt), dtype=np.float32),
            np.zeros((0, ctx_dim), dtype=np.float32),
            empty,
            empty.copy(),
            coords,
            p_lin,
        )

    bi, si = coords[:, 0], coords[:, 1]
    is_q = (si == 0).astype(np.float32)
    is_8 = (si == 24).astype(np.float32)
    is_16 = ((si == 12) | (si == 36)).astype(np.float32)
    is_24 = ((si % 8 == 0) & (si % 24 != 0)).astype(np.float32)
    is_32 = ((si % 6 == 0) & (si % 12 != 0)).astype(np.float32)
    safe_dens = max(
        float(target_density) if math.isfinite(float(target_density)) else 1.5, 0.05
    )
    safe_bpm = max(float(bpm) if math.isfinite(float(bpm)) else 140.0, 40.0)
    log_dens = np.full(bi.shape, math.log(safe_dens), dtype=np.float32)
    log_bpm = np.full(bi.shape, math.log(safe_bpm / 140.0), dtype=np.float32)
    bar_ph = np.stack(
        [((bi - b0) % 4 == k).astype(np.float32) for k in range(4)], axis=1
    )
    parts: list[np.ndarray] = [
        np.stack([is_q, is_8, is_16, is_24, is_32, log_dens, log_bpm], axis=1),
        bar_ph,
    ]

    if include_nbr:
        flat_lin = p_lin.reshape(-1)
        fidx = bi * n_slots + si
        n_flat = flat_lin.size
        nbrs: list[np.ndarray] = []
        for off in (4, 8, 12, 24):
            pl = flat_lin[np.clip(fidx - off, 0, n_flat - 1)]
            pr = flat_lin[np.clip(fidx + off, 0, n_flat - 1)]
            nbrs.append(np.maximum(pl, pr))
            nbrs.append(0.5 * (pl + pr))
        prev_b = np.clip(bi - 1, 0, n_beats - 1)
        next_b = np.clip(bi + 1, 0, n_beats - 1)
        nbrs.append(0.5 * (p_lin[prev_b, si] + p_lin[next_b, si]))
        nbrs.append(np.maximum(p_lin[prev_b, si], p_lin[next_b, si]))
        if include_b2:
            prev2_b = np.clip(bi - 2, 0, n_beats - 1)
            next2_b = np.clip(bi + 2, 0, n_beats - 1)
            nbrs.append(0.5 * (p_lin[prev2_b, si] + p_lin[next2_b, si]))
            nbrs.append(np.maximum(p_lin[prev2_b, si], p_lin[next2_b, si]))
            valid_p = np.where(al_mask[None, :], p_lin, 0.0)
            nbrs.append(valid_p.max(axis=1)[bi])
            nbrs.append(valid_p.sum(axis=1)[bi] / 4.0)
        parts.append(np.stack(nbrs, axis=1))

    ctx = np.nan_to_num(
        np.concatenate(parts, axis=1).astype(np.float32),
        nan=0.0,
        posinf=0.0,
        neginf=0.0,
    )
    mp_valid = np.ascontiguousarray(mp[:, bi, si].T, dtype=np.float32)
    return (
        mp_valid,
        ctx,
        z_lin[bi, si].astype(np.float32),
        gate_grid[bi, si].astype(np.float32),
        coords,
        p_lin,
    )


@dataclasses.dataclass(frozen=True)
class Stage1EnsembleCombiner:
    """Bagged runtime Stage-1 onset ensemble combiner wrapper."""

    models: tuple[PowerMonotoneCombiner, ...]
    n_members: int
    include_nbr: bool
    include_b2: bool
    base_weights: tuple[float, ...]
    checkpoint_path: str | None = None
    metadata: dict[str, Any] = dataclasses.field(default_factory=dict)

    def to(self, device: str | torch.device) -> Stage1EnsembleCombiner:
        """Move all bagged combiner fold modules to ``device`` in place."""
        target = runtime.resolve_device(device)
        for m in self.models:
            m.to(target)
            m.eval()
        return self

    @property
    def device(self) -> torch.device:
        """Return the current parameter device of the first fold module."""
        return next(self.models[0].parameters()).device

    def combine_probs(
        self,
        member_probs: np.ndarray,
        *,
        weights: collections.abc.Sequence[float] | np.ndarray | None = None,
        allowed_slots: collections.abc.Collection[int] | None = None,
        target_density: float = 1.5,
        bpm: float = 140.0,
        intro_b0: int = 0,
        audio_nonzero: np.ndarray | None = None,
    ) -> np.ndarray:
        """Combine stacked Stage-1 member probability grids ``(M, B, S) -> (B, S)``."""
        arr = np.asarray(member_probs, dtype=np.float32)
        if arr.ndim != 3:
            raise ValueError(f"Expected member_probs shape (M, B, S), got {arr.shape}")
        if arr.shape[0] != self.n_members:
            raise ValueError(
                f"Stage-1 combiner expects {self.n_members} members, got {arr.shape[0]}"
            )
        w_use = _validate_member_weights(
            weights if weights is not None else self.base_weights,
            self.n_members,
            label="weights",
        )
        if arr.shape[1] == 0:
            return np.zeros((0, arr.shape[2]), dtype=np.float32)

        mp_valid, ctx, base_logit, gate, coords, p_lin = build_combiner_features(
            arr,
            w_use,
            allowed_slots=allowed_slots,
            target_density=target_density,
            bpm=bpm,
            intro_b0=intro_b0,
            include_nbr=self.include_nbr,
            include_b2=self.include_b2,
            audio_nonzero=audio_nonzero,
        )
        out = p_lin.copy()
        if coords.shape[0] == 0:
            return out

        dev = self.device
        with torch.inference_mode():
            mp_t = torch.from_numpy(mp_valid).to(dev)
            ctx_t = torch.from_numpy(ctx).to(dev)
            bw_t = torch.from_numpy(w_use).to(dev)
            bz_t = torch.from_numpy(base_logit).to(dev)
            g_t = torch.from_numpy(gate).to(dev)

            prob_acc = torch.zeros_like(bz_t)
            for model in self.models:
                model.eval()
                prob_acc += torch.sigmoid(model(mp_t, ctx_t, bw_t, bz_t, g_t))
            prob_avg = (
                (prob_acc / float(len(self.models))).clamp(0.0, 1.0).cpu().numpy()
            )

        prob_avg_f32 = prob_avg.astype(np.float32)
        bi, si = coords[:, 0], coords[:, 1]
        out[bi, si] = np.where(gate <= 0.0, p_lin[bi, si], prob_avg_f32)
        return out


def validate_combiner_for_member_count(
    combiner: Stage1EnsembleCombiner,
    n_members: int,
) -> None:
    """Validate that ``combiner`` matches ``n_members``."""
    if int(combiner.n_members) != int(n_members):
        raise ValueError(
            f"Stage-1 combiner expects {combiner.n_members} members, "
            f"but ensemble has {n_members} models."
        )


def save_stage1_combiner(
    output_path: str | pathlib.Path,
    *,
    fold_states: collections.abc.Sequence[dict[str, torch.Tensor]],
    n_members: int,
    ctx_dim: int,
    hidden: int = DEFAULT_HIDDEN_DIM,
    dropout: float = DEFAULT_DROPOUT,
    include_nbr: bool = True,
    include_b2: bool = True,
    base_weights: collections.abc.Sequence[float],
    metadata: dict[str, Any] | None = None,
) -> pathlib.Path:
    """Serialize a bagged :class:`PowerMonotoneCombiner` checkpoint to disk."""
    if not fold_states:
        raise ValueError("fold_states must be non-empty")
    exp_ctx_dim = expected_combiner_ctx_dim(
        include_nbr=bool(include_nbr),
        include_b2=bool(include_b2),
    )
    if int(ctx_dim) != exp_ctx_dim:
        raise ValueError(
            f"ctx_dim={int(ctx_dim)} does not match expected {exp_ctx_dim} "
            f"for include_nbr={bool(include_nbr)}, include_b2={bool(include_b2)}"
        )
    bw = _validate_member_weights(base_weights, n_members, label="base_weights")
    dest = pathlib.Path(output_path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    payload: dict[str, Any] = {
        "format": CHECKPOINT_FORMAT,
        "n_members": int(n_members),
        "ctx_dim": int(ctx_dim),
        "hidden": int(hidden),
        "dropout": float(dropout),
        "include_nbr": bool(include_nbr),
        "include_b2": bool(include_b2),
        "base_weights": [float(x) for x in bw],
        "fold_states": [
            {k: v.detach().cpu() for k, v in st.items()} for st in fold_states
        ],
        "metadata": dict(metadata or {}),
    }
    torch.save(payload, dest)
    return dest.resolve()


def load_stage1_combiner(
    checkpoint_path: str | pathlib.Path,
    *,
    device: str | torch.device | None = None,
) -> Stage1EnsembleCombiner:
    """Load and validate a serialized :class:`Stage1EnsembleCombiner` checkpoint."""
    path = pathlib.Path(checkpoint_path)
    if not path.is_file():
        raise FileNotFoundError(f"Stage-1 combiner checkpoint not found: {path}")
    payload = torch.load(path, map_location="cpu", weights_only=True)
    if not isinstance(payload, dict) or payload.get("format") != CHECKPOINT_FORMAT:
        raise ValueError(
            f"Invalid Stage-1 combiner checkpoint {path}: expected format "
            f"{CHECKPOINT_FORMAT!r}, got {payload.get('format') if isinstance(payload, dict) else type(payload).__name__!r}"
        )
    if "n_members" not in payload or "ctx_dim" not in payload:
        raise ValueError(
            f"Invalid Stage-1 combiner checkpoint {path}: missing n_members or ctx_dim"
        )
    n_members = int(payload["n_members"])
    ctx_dim = int(payload["ctx_dim"])
    hidden = int(payload.get("hidden", DEFAULT_HIDDEN_DIM))
    dropout = float(payload.get("dropout", DEFAULT_DROPOUT))
    include_nbr = bool(payload.get("include_nbr", True))
    include_b2 = bool(payload.get("include_b2", True))
    exp_ctx_dim = expected_combiner_ctx_dim(
        include_nbr=include_nbr,
        include_b2=include_b2,
    )
    if ctx_dim != exp_ctx_dim:
        raise ValueError(
            f"Stage-1 combiner checkpoint {path} has ctx_dim={ctx_dim}, "
            f"expected {exp_ctx_dim} for include_nbr={include_nbr}, include_b2={include_b2}"
        )
    fold_states = payload.get("fold_states")
    if not isinstance(fold_states, list) or not fold_states:
        raise ValueError(f"Stage-1 combiner checkpoint {path} has empty fold_states")
    if any(not isinstance(st, dict) for st in fold_states):
        raise ValueError(
            f"Stage-1 combiner checkpoint {path} has non-dict fold_states entry"
        )
    raw_bw = payload.get("base_weights")
    if not isinstance(raw_bw, (list, tuple)):
        raise ValueError(f"Stage-1 combiner checkpoint {path} has invalid base_weights")
    bw_norm = tuple(
        float(x)
        for x in _validate_member_weights(
            raw_bw,
            n_members,
            label=f"Stage-1 combiner checkpoint {path} base_weights",
        )
    )

    target = runtime.resolve_device(device)
    models: list[PowerMonotoneCombiner] = []
    for st in fold_states:
        model = PowerMonotoneCombiner(
            n_members,
            ctx_dim,
            hidden=hidden,
            dropout=dropout,
        )
        model.load_state_dict(st)
        if not bool(torch.all(torch.isfinite(model.c_sd))) or bool(
            torch.any(model.c_sd <= 0.0)
        ):
            raise ValueError(
                f"Stage-1 combiner {path} has non-positive or non-finite c_sd"
            )
        if not bool(torch.all(torch.isfinite(model.c_mu))) or any(
            not bool(torch.all(torch.isfinite(p))) for p in model.parameters()
        ):
            raise ValueError(f"Stage-1 combiner {path} has non-finite weights/buffers")
        model.to(target).eval()
        models.append(model)

    return Stage1EnsembleCombiner(
        models=tuple(models),
        n_members=n_members,
        include_nbr=include_nbr,
        include_b2=include_b2,
        base_weights=bw_norm,
        checkpoint_path=str(path),
        metadata=dict(payload.get("metadata") or {}),
    )
