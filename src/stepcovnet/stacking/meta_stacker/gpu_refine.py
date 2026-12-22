"""Batched GPU/CUDA-graph step-logit refinement helpers for CausalEnsembleMetaStacker."""

from __future__ import annotations

import collections.abc
from typing import Any

import numpy as np
import torch

from stepcovnet.stacking.meta_stacker_cudagraph import (
    clear_meta_cg_cache,
    get_or_create_meta_cg_runner,
)
from stepcovnet.stacking.meta_stacker_features import (
    _ACTIVE_PANEL_FRAC,
    _LOG1P_MAX_BEATS,
    _LOG_N_ACTIVE_NOTE_KINDS,
    _LOG_N_ARROW_CLASSES,
    _LOG_N_NOTE_KINDS,
    _NOTE_KIND_ONEHOT,
    AUX_LOGIT_SCALE,
    AUX_PROB_EPS,
    META_NORM_EPS,
    META_PROB_EPS,
    META_VAR_EPS,
    STAGE2A_LOGIT_MAX,
    STAGE2A_LOGP_MIN,
    compute_backbone_weights,
    fill_step_crossed_row,
    normalize_weights,
    sanitize_stage1_aux_array,
    stage1_aux_input_dim,
)
from stepcovnet.stage2 import constants, hold_state

__all__ = [
    "compute_kind_cal_gpu_extras",
    "ensure_gpu_meta_buffers",
    "refine_step_logits_batched",
    "refine_step_logits_from_gpu_inputs",
]


def _resolve_concrete_device(device: torch.device) -> torch.device:
    if device.type == "cuda" and device.index is None and torch.cuda.is_available():
        return torch.device("cuda", torch.cuda.current_device())
    return device


def ensure_gpu_meta_buffers(
    self: Any,
    device: torch.device,
    weights: collections.abc.Sequence[float],
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    target_dev = _resolve_concrete_device(device)
    k_val = max(1, min(int(self.top_k), constants.N_ARROW_CLASSES))
    if (
        self._gpu_cache_dev != target_dev
        or self._gpu_note_kind_onehot is None
        or self._gpu_active_panel_frac is None
        or self._gpu_rank_norm is None
    ):
        self._gpu_cache_dev = target_dev
        self._gpu_note_kind_onehot = torch.from_numpy(_NOTE_KIND_ONEHOT).to(
            device=target_dev, dtype=torch.float32
        )
        self._gpu_active_panel_frac = torch.from_numpy(_ACTIVE_PANEL_FRAC).to(
            device=target_dev, dtype=torch.float32
        )
        self._gpu_rank_norm = torch.arange(
            k_val, device=target_dev, dtype=torch.float32
        ) / max(1.0, float(k_val - 1))
        if self._gpu_fam_groups:
            fw_np = np.zeros(
                (len(self._gpu_fam_groups), self.n_models), dtype=np.float32
            )
            for fi, grp in enumerate(self._gpu_fam_groups):
                fw_np[fi, grp] = 1.0 / float(len(grp))
            self._gpu_fam_weights = torch.from_numpy(fw_np).to(device=target_dev)
        else:
            self._gpu_fam_weights = None
    w_key = tuple(float(w) for w in weights)
    if (
        self._gpu_weights_t is None
        or self._gpu_weights_key != w_key
        or self._gpu_weights_t.device != target_dev
    ):
        if self._gpu_weights_t is not None and self.use_kind_calibration_features:
            clear_meta_cg_cache(self)
        w_np = normalize_weights(self.n_models, w_key).astype(np.float32)
        self._gpu_weights_key = w_key
        self._gpu_weights_t = torch.from_numpy(w_np).to(device=target_dev)
        bb_w_np = (
            compute_backbone_weights(self.n_models, w_np, self._gpu_bb_groups)
            if self._gpu_bb_groups
            else None
        )
        self._gpu_bb_weights = (
            torch.from_numpy(bb_w_np).to(device=target_dev)
            if bb_w_np is not None
            else None
        )
    assert (
        self._gpu_weights_t is not None
        and self._gpu_note_kind_onehot is not None
        and self._gpu_active_panel_frac is not None
        and self._gpu_rank_norm is not None
    )
    return (
        self._gpu_weights_t,
        self._gpu_note_kind_onehot,
        self._gpu_active_panel_frac,
        self._gpu_rank_norm,
    )


def compute_kind_cal_gpu_extras(
    self: Any,
    *,
    probs: torch.Tensor,
    base_p: torch.Tensor,
    base_lp_k: torch.Tensor,
    p_mk: torch.Tensor,
    top_idx: torch.Tensor,
    nk_onehot: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute cross-backbone and 5-way note-kind calibration features on GPU."""
    b = int(probs.shape[0])
    k_val = int(top_idx.shape[1])
    target_dev = probs.device

    nk_m = torch.matmul(probs, nk_onehot)
    nk_base = torch.matmul(base_p, nk_onehot).clamp(META_PROB_EPS, 1.0)
    nk_base_lp = torch.log(nk_base)
    cand_nk_oh = nk_onehot[top_idx]

    cand_nk_base = torch.einsum("bkf,bf->bk", cand_nk_oh, nk_base)
    cand_share_of_nk = torch.exp(base_lp_k) / cand_nk_base.clamp(min=META_VAR_EPS)
    nk_m_std_cand = torch.einsum(
        "bkf,bf->bk", cand_nk_oh, nk_m.std(dim=1, unbiased=False)
    )

    bb_w = self._gpu_bb_weights
    if bb_w is not None:
        p_bb_k = torch.einsum("gm,bmk->bgk", bb_w, p_mk)
        nk_bb = torch.einsum("gm,bmk->bgk", bb_w, nk_m)
        bb_cand_p_diff = p_bb_k[:, 0, :] - p_bb_k[:, 1, :]
        bb_cand_lp_diff = torch.log(
            p_bb_k[:, 0, :].clamp(min=META_PROB_EPS)
        ) - torch.log(p_bb_k[:, 1, :].clamp(min=META_PROB_EPS))
        bb_nk_diff = nk_bb[:, 0, :] - nk_bb[:, 1, :]
        cand_bb_nk_diff = torch.einsum("bkf,bf->bk", cand_nk_oh, bb_nk_diff)
        bb_nk_l1 = 0.5 * bb_nk_diff.abs().sum(dim=-1)
    else:
        bb_cand_p_diff = torch.zeros((b, k_val), device=target_dev, dtype=torch.float32)
        bb_cand_lp_diff = torch.zeros(
            (b, k_val), device=target_dev, dtype=torch.float32
        )
        bb_nk_diff = torch.zeros(
            (b, constants.N_NOTE_KINDS), device=target_dev, dtype=torch.float32
        )
        cand_bb_nk_diff = torch.zeros(
            (b, k_val), device=target_dev, dtype=torch.float32
        )
        bb_nk_l1 = torch.zeros((b,), device=target_dev, dtype=torch.float32)

    cand_extra = torch.stack(
        [
            cand_nk_base,
            cand_share_of_nk,
            nk_m_std_cand,
            bb_cand_p_diff,
            bb_cand_lp_diff,
            cand_bb_nk_diff,
        ],
        dim=-1,
    )

    nk_ent = -(nk_base * nk_base_lp).sum(dim=-1) / _LOG_N_NOTE_KINDS
    nk_top2 = torch.topk(nk_base, k=2, dim=-1, sorted=True).values
    nk_top1_top2_margin = torch.log(nk_top2[:, 0]) - torch.log(nk_top2[:, 1])
    nk_hs_minus_tap_lp = nk_base_lp[:, 2] - nk_base_lp[:, 0]
    nk_jmp_minus_tap_lp = nk_base_lp[:, 1] - nk_base_lp[:, 0]
    step_extra = torch.cat(
        [
            nk_base,
            nk_ent.unsqueeze(-1),
            nk_top1_top2_margin.unsqueeze(-1),
            nk_hs_minus_tap_lp.unsqueeze(-1),
            nk_jmp_minus_tap_lp.unsqueeze(-1),
            bb_nk_diff,
            bb_nk_l1.unsqueeze(-1),
        ],
        dim=-1,
    )
    return cand_extra, step_extra


def _compute_stage1_aux_gpu_extras(
    *,
    mode: str,
    base_p: torch.Tensor,
    top_idx: torch.Tensor,
    nk_onehot: torch.Tensor,
    s1_aux: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute Stage-1 or Stage-2A aux candidate and step scalar features on GPU."""
    eps = AUX_PROB_EPS
    scale = AUX_LOGIT_SCALE
    nk_base = torch.matmul(base_p, nk_onehot).clamp(META_PROB_EPS, 1.0)
    cand_nk_oh = nk_onehot[top_idx]  # (B, K, 5)

    if mode == "stage2a":
        nk_base_lp = torch.log(nk_base)
        n_active = constants.N_ACTIVE_NOTE_KINDS
        lp4 = s1_aux[:, :n_active].clamp(STAGE2A_LOGP_MIN, 0.0)
        ha_l = s1_aux[:, n_active].clamp(-STAGE2A_LOGIT_MAX, STAGE2A_LOGIT_MAX)
        p4 = torch.exp(lp4)
        p4 = p4 / p4.sum(dim=-1, keepdim=True).clamp(min=META_PROB_EPS)
        ha_scaled = ha_l / scale
        ha_p = torch.sigmoid(ha_l)
        zeros_b = torch.zeros_like(ha_l).unsqueeze(-1)
        s2a_lp5 = torch.cat([lp4, zeros_b], dim=-1)
        s2a_p5 = torch.cat([p4, zeros_b], dim=-1)

        cand_s2a_lp = torch.einsum("bkf,bf->bk", cand_nk_oh, s2a_lp5)
        cand_s2a_p = torch.einsum("bkf,bf->bk", cand_nk_oh, s2a_p5)
        cand_s2_lp = torch.einsum("bkf,bf->bk", cand_nk_oh, nk_base_lp)
        cand_s2_p = torch.einsum("bkf,bf->bk", cand_nk_oh, nk_base)
        cand_ha_signed = (
            cand_nk_oh[:, :, 2] - cand_nk_oh[:, :, 3]
        ) * ha_scaled.unsqueeze(-1)
        cand_extra = torch.stack(
            [
                cand_s2a_lp,
                cand_s2a_p,
                cand_s2a_lp - cand_s2_lp,
                cand_s2a_p - cand_s2_p,
                cand_ha_signed,
            ],
            dim=-1,
        )
        s2a_ent = (
            -(p4 * torch.log(p4.clamp(min=META_PROB_EPS))).sum(dim=-1)
            / _LOG_N_ACTIVE_NOTE_KINDS
        )
        s2a_l1_gap = 0.5 * (p4 - nk_base[:, :n_active]).abs().sum(dim=-1)
        step_extra = torch.stack(
            [
                lp4[:, 0],
                lp4[:, 1],
                lp4[:, 2],
                lp4[:, 3],
                ha_scaled,
                ha_p,
                lp4[:, 2] - nk_base_lp[:, 2],
                lp4[:, 3] - nk_base_lp[:, 3],
                lp4[:, 1] - nk_base_lp[:, 1],
                s2a_ent,
                s2a_l1_gap,
            ],
            dim=-1,
        )
        return cand_extra, step_extra

    p_jump = s1_aux[:, 0].clamp(0.0, 1.0)
    p_hs = s1_aux[:, 1].clamp(0.0, 1.0)
    p_he = s1_aux[:, 2].clamp(0.0, 1.0)
    p_j_c = p_jump.clamp(eps, 1.0 - eps)
    lj = torch.log(p_j_c / (1.0 - p_j_c)) / scale

    if mode == "jump":
        is_jmp = cand_nk_oh[:, :, 1]
        gap_j = p_jump - nk_base[:, 1]
        cand_extra = torch.stack(
            [
                is_jmp * p_jump.unsqueeze(-1),
                is_jmp * lj.unsqueeze(-1),
                is_jmp * gap_j.unsqueeze(-1),
            ],
            dim=-1,
        )
        step_extra = torch.stack([p_jump, lj, gap_j], dim=-1)
        return cand_extra, step_extra

    p_hs_c = p_hs.clamp(eps, 1.0 - eps)
    lhs = torch.log(p_hs_c / (1.0 - p_hs_c)) / scale
    p_he_c = p_he.clamp(eps, 1.0 - eps)
    lhe = torch.log(p_he_c / (1.0 - p_he_c)) / scale
    p_tap = (1.0 - p_jump - p_hs - p_he).clamp(eps, 1.0 - eps)
    ltap = torch.log(p_tap / (1.0 - p_tap)) / scale
    zeros_b = torch.zeros_like(p_jump)
    s1_nk = torch.stack([p_tap, p_jump, p_hs, p_he, zeros_b], dim=-1)
    s1_nk_l = torch.stack([ltap, lj, lhs, lhe, zeros_b], dim=-1)

    cand_s1_p = torch.einsum("bkf,bf->bk", cand_nk_oh, s1_nk)
    cand_s1_l = torch.einsum("bkf,bf->bk", cand_nk_oh, s1_nk_l)
    cand_s2_p = torch.einsum("bkf,bf->bk", cand_nk_oh, nk_base)
    cand_extra = torch.stack([cand_s1_p, cand_s1_l, cand_s1_p - cand_s2_p], dim=-1)
    step_extra = torch.stack(
        [
            p_jump,
            lj,
            p_jump - nk_base[:, 1],
            p_hs,
            lhs,
            p_hs - nk_base[:, 2],
            p_he,
            lhe,
            p_he - nk_base[:, 3],
        ],
        dim=-1,
    )
    return cand_extra, step_extra


def refine_step_logits_from_gpu_inputs(
    self: Any,
    step_logits_gpu: torch.Tensor,
    *,
    w_t: torch.Tensor,
    nk_onehot: torch.Tensor,
    act_frac: torch.Tensor,
    rank_norm: torch.Tensor,
    legal_t: torch.Tensor,
    crossed_full: torch.Tensor,
    cpu_tail_t: torch.Tensor,
    hidden_t: torch.Tensor | None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Pure-GPU step feature extraction and residual refinement."""
    b = int(step_logits_gpu.shape[0])
    k_val = int(rank_norm.shape[0])
    target_dev = step_logits_gpu.device

    logits_f = step_logits_gpu.float()
    probs = torch.softmax(logits_f, dim=-1).clamp(min=META_PROB_EPS)
    log_probs = torch.log(probs)
    base_p = torch.einsum("m,bmc->bc", w_t, probs)
    base_p = base_p / base_p.sum(dim=-1, keepdim=True).clamp(min=META_NORM_EPS)
    base_lp_full = torch.log(base_p.clamp(min=META_NORM_EPS))

    base_lp_k, top_idx = torch.topk(base_lp_full, k=k_val, dim=-1, sorted=True)
    idx_exp = top_idx.unsqueeze(1).expand(b, self.n_models, k_val)
    p_mk = torch.gather(probs, -1, idx_exp)
    lp_mk = torch.gather(log_probs, -1, idx_exp)
    lp_rel = lp_mk - base_lp_k.unsqueeze(1)

    top1_cls = probs.argmax(dim=-1, keepdim=True)
    top1_vote = (top1_cls == top_idx.unsqueeze(1)).float().mean(dim=1)
    top3_k = min(3, constants.N_ARROW_CLASSES)
    top3_cls = torch.topk(probs, k=top3_k, dim=-1, sorted=False).indices
    top3_vote = (
        (top3_cls.unsqueeze(-1) == top_idx.unsqueeze(1).unsqueeze(2))
        .any(dim=2)
        .float()
        .mean(dim=1)
    )

    fam_w = self._gpu_fam_weights
    if fam_w is not None:
        fam_lp = torch.einsum("fm,bmk->bfk", fam_w, lp_mk)
        fam_range = fam_lp.max(dim=1).values - fam_lp.min(dim=1).values
        fam_std = fam_lp.std(dim=1, unbiased=False)
        top1_p_all = torch.gather(
            probs, -1, top_idx[:, :1].unsqueeze(1).expand(b, self.n_models, 1)
        ).squeeze(-1)
        fam_top1_p = torch.einsum("fm,bm->bf", fam_w, top1_p_all)
        fam_top1_spread = fam_top1_p.std(dim=1, unbiased=False)
    else:
        fam_range = torch.zeros((b, k_val), device=target_dev, dtype=torch.float32)
        fam_std = torch.zeros((b, k_val), device=target_dev, dtype=torch.float32)
        fam_top1_spread = torch.zeros((b,), device=target_dev, dtype=torch.float32)

    cand_valid = torch.gather(legal_t, -1, top_idx)
    crossed_k = torch.gather(crossed_full, -1, top_idx)

    gap_top1 = base_lp_k - base_lp_k[:, :1]
    cand_stats = torch.stack(
        [
            lp_mk.mean(dim=1),
            lp_mk.std(dim=1, unbiased=False),
            lp_mk.min(dim=1).values,
            lp_mk.max(dim=1).values,
            p_mk.mean(dim=1),
            p_mk.std(dim=1, unbiased=False),
            p_mk.max(dim=1).values,
            top1_vote,
            top3_vote,
            fam_range,
            fam_std,
            rank_norm.unsqueeze(0).expand(b, k_val),
            gap_top1,
        ],
        dim=-1,
    )
    cand_xf_parts = [
        lp_mk.transpose(1, 2),
        lp_rel.transpose(1, 2),
        p_mk.transpose(1, 2),
        cand_stats,
        nk_onehot[top_idx],
        act_frac[top_idx].unsqueeze(-1),
        cand_valid.float().unsqueeze(-1),
        crossed_k.unsqueeze(-1),
    ]
    step_extra_parts: list[torch.Tensor] = []
    if self.use_kind_calibration_features:
        cand_extra, step_extra_kc = self._compute_kind_cal_gpu_extras(
            probs=probs,
            base_p=base_p,
            base_lp_k=base_lp_k,
            p_mk=p_mk,
            top_idx=top_idx,
            nk_onehot=nk_onehot,
        )
        cand_xf_parts.append(cand_extra)
        step_extra_parts.append(step_extra_kc)
    s1_aux_mode = getattr(self, "stage1_aux_mode", "none")
    base_tail_dim = 3 + constants.N_PANELS + len(constants.DIFFICULTY_LABELS)
    if s1_aux_mode != "none":
        aux_in_dim = stage1_aux_input_dim(s1_aux_mode)
        s1_aux_t = (
            cpu_tail_t[:, base_tail_dim : base_tail_dim + aux_in_dim]
            if int(cpu_tail_t.shape[1]) >= base_tail_dim + aux_in_dim
            else torch.zeros((b, aux_in_dim), device=target_dev, dtype=torch.float32)
        )
        s1_cand_extra, s1_step_extra = _compute_stage1_aux_gpu_extras(
            mode=s1_aux_mode,
            base_p=base_p,
            top_idx=top_idx,
            nk_onehot=nk_onehot,
            s1_aux=s1_aux_t,
        )
        cand_xf_parts.append(s1_cand_extra)
        step_extra_parts.append(s1_step_extra)
    cand_xf = torch.cat(cand_xf_parts, dim=-1)

    mix_ent = (
        -(
            base_p.clamp(min=META_PROB_EPS) * torch.log(base_p.clamp(min=META_PROB_EPS))
        ).sum(dim=-1)
        / _LOG_N_ARROW_CLASSES
    )
    m_ent = -(probs * log_probs).sum(dim=-1) / _LOG_N_ARROW_CLASSES
    ent_mean = m_ent.mean(dim=1)
    ent_std = m_ent.std(dim=1, unbiased=False)
    js_div = torch.clamp(mix_ent - ent_mean, min=0.0)
    top1_agree = (top1_cls.squeeze(-1) == top_idx[:, :1]).float().mean(dim=1)
    top1_top2_margin = base_lp_k[:, 0] - base_lp_k[:, min(1, k_val - 1)]
    top1_top5_margin = base_lp_k[:, 0] - base_lp_k[:, min(4, k_val - 1)]
    topk_mass = torch.gather(base_p, -1, top_idx).sum(dim=-1).clamp(0.0, 1.0)

    top_w = torch.softmax(base_lp_k, dim=-1)
    pool_mean = (top_w.unsqueeze(-1) * cand_xf).sum(dim=1)
    pool_var = (top_w.unsqueeze(-1) * (cand_xf - pool_mean.unsqueeze(1)) ** 2).sum(
        dim=1
    )
    pool_std = torch.sqrt(torch.clamp(pool_var, min=0.0) + META_VAR_EPS)

    scalars = torch.stack(
        [
            cpu_tail_t[:, 0],
            mix_ent,
            ent_mean,
            ent_std,
            js_div,
            top1_agree,
            fam_top1_spread,
            top1_top2_margin,
            top1_top5_margin,
            topk_mass,
            cpu_tail_t[:, 1],
            cpu_tail_t[:, 2],
        ],
        dim=-1,
    )
    step_parts = [scalars, cpu_tail_t[:, 3:base_tail_dim]]
    if step_extra_parts:
        step_parts.extend(step_extra_parts)
    step_parts.extend([pool_mean, pool_std])
    step_xf = torch.cat(step_parts, dim=-1)
    delta_z, next_hidden = self.forward_step(
        base_lp_k,
        cand_xf,
        step_xf,
        hidden=hidden_t,
        cand_valid_mask=cand_valid,
    )
    out_logits = self.apply_full_logits(base_lp_full, top_idx, delta_z)
    return out_logits, next_hidden


def refine_step_logits_batched(
    self: Any,
    step_logits_gpu: torch.Tensor,
    *,
    weights: collections.abc.Sequence[float] | None = None,
    holding: np.ndarray,
    is_last_step: np.ndarray,
    progress: np.ndarray,
    delta_beat_prev: np.ndarray,
    delta_beat_next: np.ndarray,
    diff_onehot: np.ndarray,
    foot_states: collections.abc.Sequence[hold_state.FootStanceState | None]
    | None = None,
    step_beats: np.ndarray | None = None,
    step_times_sec: np.ndarray | None = None,
    stage1_aux_probs: np.ndarray | None = None,
    hidden: torch.Tensor | None = None,
    use_cudagraph: bool = True,
    precomputed_legal_np: np.ndarray | None = None,
    precomputed_crossed_np: np.ndarray | None = None,
    precomputed_tail_np: np.ndarray | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Batched GPU meta-stacker refinement over stacked logits ``(B, M, 256)``."""
    if step_logits_gpu.ndim != 3 or int(step_logits_gpu.shape[1]) != self.n_models:
        raise ValueError(
            f"Expected step_logits_gpu shape (B, {self.n_models}, 256), "
            f"got {tuple(step_logits_gpu.shape)}"
        )
    b = int(step_logits_gpu.shape[0])
    target_dev = step_logits_gpu.device
    eff_weights = weights if weights is not None else self.weights
    w_t, nk_onehot, act_frac, rank_norm = self._ensure_gpu_meta_buffers(
        target_dev, eff_weights
    )

    # Build tiny per-chart legality and crossed single-tap panel masks on CPU (< 2 KB).
    if precomputed_legal_np is not None:
        legal_np = precomputed_legal_np
    else:
        legal_np = np.empty((b, constants.N_ARROW_CLASSES), dtype=bool)
        for bi in range(b):
            legal_np[bi] = hold_state.valid_action_mask(
                holding[bi], is_last_step=bool(is_last_step[bi])
            )

    if precomputed_crossed_np is not None:
        crossed_full_np = precomputed_crossed_np
    else:
        crossed_full_np = np.empty((b, constants.N_ARROW_CLASSES), dtype=np.float32)
        for bi in range(b):
            fs = foot_states[bi] if foot_states is not None else None
            sb = float(step_beats[bi]) if step_beats is not None else None
            st = float(step_times_sec[bi]) if step_times_sec is not None else None
            fill_step_crossed_row(crossed_full_np[bi], fs, sb, st)

    if precomputed_tail_np is not None:
        cpu_tail_np = precomputed_tail_np
    else:
        db_prev_np = (
            np.log1p(
                np.clip(
                    np.asarray(delta_beat_prev, dtype=np.float32),
                    0.0,
                    float(constants.MAX_DELTA_BEATS),
                )
            )
            / _LOG1P_MAX_BEATS
        ).astype(np.float32)
        db_next_np = (
            np.log1p(
                np.clip(
                    np.asarray(delta_beat_next, dtype=np.float32),
                    0.0,
                    float(constants.MAX_DELTA_BEATS),
                )
            )
            / _LOG1P_MAX_BEATS
        ).astype(np.float32)
        tail_parts = [
            np.asarray(progress, dtype=np.float32).reshape(b, 1),
            db_prev_np.reshape(b, 1),
            db_next_np.reshape(b, 1),
            np.asarray(holding, dtype=np.float32).reshape(b, constants.N_PANELS),
            np.asarray(diff_onehot, dtype=np.float32).reshape(
                b, len(constants.DIFFICULTY_LABELS)
            ),
        ]
        if getattr(self, "stage1_aux_mode", "none") != "none":
            tail_parts.append(
                sanitize_stage1_aux_array(
                    stage1_aux_probs,
                    expected_leading=(b,),
                    mode=self.stage1_aux_mode,
                )
            )
        cpu_tail_np = np.concatenate(tail_parts, axis=-1)
    base_tail_dim = 3 + constants.N_PANELS + len(constants.DIFFICULTY_LABELS)
    if (
        getattr(self, "stage1_aux_mode", "none") != "none"
        and int(cpu_tail_np.shape[1]) == base_tail_dim
    ):
        s1_aux_np = sanitize_stage1_aux_array(
            stage1_aux_probs,
            expected_leading=(b,),
            mode=self.stage1_aux_mode,
        )
        cpu_tail_np = np.concatenate([cpu_tail_np, s1_aux_np], axis=-1)

    if use_cudagraph and target_dev.type == "cuda":
        runner = get_or_create_meta_cg_runner(
            self,
            batch_size=b,
            device=target_dev,
            weights_key=tuple(float(x) for x in eff_weights),
            w_t=w_t,
            nk_onehot=nk_onehot,
            act_frac=act_frac,
            rank_norm=rank_norm,
            tail_dim=int(cpu_tail_np.shape[1]),
        )
        if runner is not None:
            return runner.run_step(
                step_logits_gpu,
                legal_np=legal_np,
                crossed_full_np=crossed_full_np,
                cpu_tail_np=cpu_tail_np,
                hidden=hidden,
            )

    legal_t = torch.from_numpy(legal_np).to(device=target_dev)
    crossed_full = torch.from_numpy(crossed_full_np).to(device=target_dev)
    cpu_tail_t = torch.from_numpy(cpu_tail_np).to(device=target_dev)
    return self._refine_step_logits_from_gpu_inputs(
        step_logits_gpu,
        w_t=w_t,
        nk_onehot=nk_onehot,
        act_frac=act_frac,
        rank_norm=rank_norm,
        legal_t=legal_t,
        crossed_full=crossed_full,
        cpu_tail_t=cpu_tail_t,
        hidden_t=hidden,
    )
