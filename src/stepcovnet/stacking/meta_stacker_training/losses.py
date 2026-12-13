"""Loss config, trajectory weighting, metrics, and device LUTs for meta-stacker."""

from __future__ import annotations

import dataclasses
import math

import numpy as np
import torch
from torch.nn import functional as nn_func

from stepcovnet.selection import constants, hold_state
from stepcovnet.stacking import meta_stacker_features

_ARROW_KIND_NP = np.asarray(constants.ARROW_TO_NOTE_KIND, dtype=np.int64)
_NK_ONEHOT_NP = meta_stacker_features._NOTE_KIND_ONEHOT
_IS_TAP_NP = (_ARROW_KIND_NP == 0).astype(bool)
_LOG1P_MAX_BEATS = meta_stacker_features._LOG1P_MAX_BEATS
_KIND_CAL_CAND_EXTRA_DIM = meta_stacker_features._KIND_CAL_CAND_EXTRA_DIM
_KIND_CAL_STEP_EXTRA_DIM = meta_stacker_features._KIND_CAL_STEP_EXTRA_DIM

_DEV_TABLE_CACHE: dict[str, tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = {}
_ROLLOUT_LUT_CACHE: dict[str, tuple[torch.Tensor, torch.Tensor]] = {}

__all__ = [
    "MetaStackerLossConfig",
    "Stage1JitterConfig",
    "compute_logits_metrics",
    "compute_meta_stacker_loss",
    "compute_trajectory_step_weights",
    "get_device_tables",
    "get_rollout_device_luts",
]


@dataclasses.dataclass(frozen=True)
class Stage1JitterConfig:
    """Configuration for opt-in Stage-1 timing and onset perturbation during training.

    Attributes:
        dt_jitter_sec: Gaussian onset timestamp perturbation std in seconds
            (clipped to ``+/- 3 * dt_jitter_sec``; ``0.0`` disables).
        onset_drop_prob: Probability in ``[0.0, 1.0]`` of dropping an existing
            ground-truth onset to simulate a Stage-1 false negative.
        onset_insert_prob: Probability in ``[0.0, 1.0]`` per inter-step interval
            of inserting a spurious onset (target ``-100``) to simulate a Stage-1
            false positive.
        insert_logit_noise_std: Gaussian noise std added to neighbor-copied
            per-model logits at inserted spurious onsets.
    """

    dt_jitter_sec: float = 0.0
    onset_drop_prob: float = 0.0
    onset_insert_prob: float = 0.0
    insert_logit_noise_std: float = 0.15

    def __post_init__(self) -> None:
        if float(self.dt_jitter_sec) < 0.0:
            raise ValueError(
                f"dt_jitter_sec must be non-negative, got {self.dt_jitter_sec}"
            )
        if not (0.0 <= float(self.onset_drop_prob) <= 1.0):
            raise ValueError(
                f"onset_drop_prob must be in [0.0, 1.0], got {self.onset_drop_prob}"
            )
        if not (0.0 <= float(self.onset_insert_prob) <= 1.0):
            raise ValueError(
                f"onset_insert_prob must be in [0.0, 1.0], got {self.onset_insert_prob}"
            )
        if float(self.insert_logit_noise_std) < 0.0:
            raise ValueError(
                "insert_logit_noise_std must be non-negative, got "
                f"{self.insert_logit_noise_std}"
            )

    @property
    def is_active(self) -> bool:
        """Return True when any Stage-1 perturbation parameter is positive."""
        return (
            float(self.dt_jitter_sec) > 0.0
            or float(self.onset_drop_prob) > 0.0
            or float(self.onset_insert_prob) > 0.0
        )


@dataclasses.dataclass(frozen=True)
class MetaStackerLossConfig:
    """Configuration for cost-weighted, note-kind, and trajectory-DPO loss terms.

    Attributes:
        hs_target_weight: Relative CE weight when ground truth is ``hold_start``.
        jmp_target_weight: Relative CE weight when ground truth is ``jump_or_hand``.
        hold_span_bonus: Additional weight scaled by normalized GT hold duration on
            ``hold_start`` steps.
        kind_ce_weight: Weight of 5-way marginal note-kind cross-entropy loss.
        dpo_weight: Weight of pairwise hard-negative DPO loss anchored to ``base_lp_full``.
        dpo_beta: Inverse temperature scaling the DPO log-ratio margin.
        hs_dpo_weight: Per-step DPO weight on ``hold_start`` targets.
        jmp_dpo_weight: Per-step DPO weight on ``jump_or_hand`` targets.
        other_dpo_weight: Per-step DPO weight on non-hold-start/non-jump targets.
        dpo_tap_neg_only: Prefer ``single_tap`` hard negatives for ``hs``/``jmp``
            targets when available in Top-K/valid classes.
        tap_confusion_penalty: Direct penalty on predicted ``single_tap`` mass
            when ground truth is ``hold_start`` or ``jump_or_hand``.
    """

    hs_target_weight: float = 1.0
    jmp_target_weight: float = 1.0
    hold_span_bonus: float = 0.0
    kind_ce_weight: float = 0.0
    dpo_weight: float = 0.0
    dpo_beta: float = 1.0
    hs_dpo_weight: float = 1.5
    jmp_dpo_weight: float = 1.2
    other_dpo_weight: float = 0.0
    dpo_tap_neg_only: bool = True
    tap_confusion_penalty: float = 0.0


def get_device_tables(
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    key = str(device)
    cached = _DEV_TABLE_CACHE.get(key)
    if cached is not None:
        return cached
    arrow_kind_t = torch.from_numpy(_ARROW_KIND_NP).to(device=device, dtype=torch.long)
    nk_onehot_t = torch.from_numpy(_NK_ONEHOT_NP).to(device=device, dtype=torch.float32)
    is_tap_t = torch.from_numpy(_IS_TAP_NP).to(device=device, dtype=torch.bool)
    _DEV_TABLE_CACHE[key] = (arrow_kind_t, nk_onehot_t, is_tap_t)
    return arrow_kind_t, nk_onehot_t, is_tap_t


def get_rollout_device_luts(
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return cached ``(valid_lut_gpu, hold_vec_lut_gpu)`` tensors on ``device``."""
    key = str(device)
    cached = _ROLLOUT_LUT_CACHE.get(key)
    if cached is not None:
        return cached
    valid_lut = torch.from_numpy(
        np.array(hold_state.valid_action_mask_table()[:, :, 0, :], copy=True)
    ).to(device=device, dtype=torch.bool)
    hold_vec_lut = torch.from_numpy(
        np.array(hold_state.hold_bits_vec_table(), copy=True)
    ).to(device=device, dtype=torch.float32)
    _ROLLOUT_LUT_CACHE[key] = (valid_lut, hold_vec_lut)
    return valid_lut, hold_vec_lut


def compute_trajectory_step_weights(
    arrow_codes: np.ndarray,
    *,
    hold_span_bonus: float = 0.0,
) -> np.ndarray:
    """Compute per-step sequence trajectory weights from ground-truth arrow codes.

    Args:
        arrow_codes: Ground-truth arrow codes of shape ``(T,)``.
        hold_span_bonus: Extra weight added to ``hold_start`` steps proportional to
            their hold duration in ``[0, 8]`` steps.

    Returns:
        Float32 array of per-step weights of shape ``(T,)``.
    """
    codes = np.asarray(arrow_codes, dtype=np.int64)
    n_steps = int(codes.shape[0])
    weights = np.ones((n_steps,), dtype=np.float32)
    bonus = float(hold_span_bonus)
    if bonus <= 0.0 or n_steps == 0:
        return weights

    valid = (codes >= 0) & (codes < constants.N_ARROW_CLASSES)
    safe_codes = np.where(valid, codes, 0)
    digits = constants.ARROW_TO_DIGITS[safe_codes]
    for t in range(n_steps):
        if not bool(valid[t]):
            continue
        started_panels = np.flatnonzero(digits[t] == 2)
        if started_panels.size == 0:
            continue
        max_span = 1
        for panel in started_panels.tolist():
            span = 1
            for t2 in range(t + 1, n_steps):
                span += 1
                if (bool(valid[t2]) and int(digits[t2, panel]) == 3) or span >= 8:
                    break
            if span > max_span:
                max_span = span
        weights[t] += bonus * (float(min(max_span, 8)) / 8.0)
    return weights


def compute_logits_metrics(
    logits_all: np.ndarray,
    targets_all: np.ndarray,
) -> dict[str, float]:
    """Compute 256-way and note-kind calibration metrics over flattened logits.

    Args:
        logits_all: Predicted logits of shape ``(N, 256)``.
        targets_all: Ground-truth arrow codes of shape ``(N,)``.

    Returns:
        Dictionary with NLL, PPL, Top-1, Macro, Hold, Jump, ECE, KindAcc,
        HoldStart/HoldEnd accuracies, and ``hs->tap`` / ``jmp->tap`` error counts.
    """
    t_logits = torch.from_numpy(logits_all.astype(np.float32))
    t_tgt = torch.from_numpy(targets_all.astype(np.int64))
    log_p = torch.log_softmax(t_logits, dim=-1)
    nll = float(nn_func.nll_loss(log_p, t_tgt).item())
    probs = torch.exp(log_p).numpy()
    preds = np.argmax(probs, axis=-1)
    top1 = float(np.mean(preds == targets_all))

    macro_vals = []
    for cls in range(constants.N_ARROW_CLASSES):
        mask = targets_all == cls
        if np.any(mask):
            macro_vals.append(float(np.mean(preds[mask] == targets_all[mask])))
    macro_acc = float(np.mean(macro_vals)) if macro_vals else 0.0

    hold_m = constants.IS_HOLD_CLASS[targets_all]
    jump_m = constants.IS_JUMP_CLASS[targets_all]
    hold_acc = (
        float(np.mean(preds[hold_m] == targets_all[hold_m])) if np.any(hold_m) else 0.0
    )
    jump_acc = (
        float(np.mean(preds[jump_m] == targets_all[jump_m])) if np.any(jump_m) else 0.0
    )

    pred_kind = _ARROW_KIND_NP[preds]
    tgt_kind = _ARROW_KIND_NP[targets_all]
    kind_acc = float(np.mean(pred_kind == tgt_kind))
    hs_mask = tgt_kind == 2
    he_mask = tgt_kind == 3
    hold_start_acc = (
        float(np.mean(preds[hs_mask] == targets_all[hs_mask]))
        if np.any(hs_mask)
        else 0.0
    )
    hold_end_acc = (
        float(np.mean(preds[he_mask] == targets_all[he_mask]))
        if np.any(he_mask)
        else 0.0
    )
    hs_to_tap = int(np.sum((tgt_kind == 2) & (pred_kind == 0)))
    jmp_to_tap = int(np.sum((tgt_kind == 1) & (pred_kind == 0)))
    tap_to_hs = int(np.sum((tgt_kind == 0) & (pred_kind == 2)))
    tap_to_jmp = int(np.sum((tgt_kind == 0) & (pred_kind == 1)))

    max_conf = probs.max(axis=-1)
    correct = (preds == targets_all).astype(np.float64)
    bins = np.linspace(0.0, 1.0, 16)
    ece_sum = 0.0
    n_tot = float(max(1, len(targets_all)))
    for b0, b1 in zip(bins[:-1], bins[1:], strict=True):
        bm = (
            (max_conf > b0) & (max_conf <= b1)
            if b0 > 0
            else (max_conf >= 0.0) & (max_conf <= b1)
        )
        if np.any(bm):
            ece_sum += (float(np.sum(bm)) / n_tot) * abs(
                float(np.mean(correct[bm])) - float(np.mean(max_conf[bm]))
            )

    return {
        "nll": nll,
        "ppl": float(math.exp(nll)),
        "top1_acc": top1,
        "macro_acc": macro_acc,
        "hold_acc": hold_acc,
        "jump_acc": jump_acc,
        "ece": float(ece_sum),
        "kind_acc": kind_acc,
        "hold_start_acc": hold_start_acc,
        "hold_end_acc": hold_end_acc,
        "hs_to_tap": hs_to_tap,
        "jmp_to_tap": jmp_to_tap,
        "tap_to_hs": tap_to_hs,
        "tap_to_jmp": tap_to_jmp,
    }


def compute_meta_stacker_loss(
    full_logits: torch.Tensor,
    base_lp_full: torch.Tensor,
    targets: torch.Tensor,
    *,
    loss_cfg: MetaStackerLossConfig | None = None,
    traj_weights: torch.Tensor | None = None,
) -> torch.Tensor:
    """Compute cost-weighted CE, note-kind CE, tap confusion, and trajectory-DPO loss.

    Args:
        full_logits: Meta-stacker output logits ``(B, T, 256)``.
        base_lp_full: Reference base ensemble log-probs ``(B, T, 256)``.
        targets: Target class indices ``(B, T)`` with ``-100`` ignore padding.
        loss_cfg: Optional :class:`MetaStackerLossConfig`; defaults to unweighted CE.
        traj_weights: Optional per-step weights ``(B, T)``.

    Returns:
        Scalar loss tensor with finite gradients.
    """
    cfg = loss_cfg if loss_cfg is not None else MetaStackerLossConfig()
    is_plain_ce = (
        traj_weights is None
        and float(cfg.hs_target_weight) == 1.0
        and float(cfg.jmp_target_weight) == 1.0
        and float(cfg.kind_ce_weight) == 0.0
        and float(cfg.dpo_weight) == 0.0
        and float(cfg.tap_confusion_penalty) == 0.0
    )
    flat_logits = full_logits.reshape(-1, constants.N_ARROW_CLASSES)
    flat_tgt = targets.reshape(-1)
    if is_plain_ce:
        return nn_func.cross_entropy(flat_logits, flat_tgt, ignore_index=-100)

    valid = flat_tgt != -100

    arrow_kind_t, nk_onehot_t, is_tap_t = get_device_tables(flat_logits.device)
    safe_tgt = torch.where(valid, flat_tgt, 0)
    gt_kind = arrow_kind_t[safe_tgt]

    step_w = torch.ones_like(flat_tgt, dtype=torch.float32)
    if float(cfg.hs_target_weight) != 1.0:
        step_w = torch.where(gt_kind == 2, float(cfg.hs_target_weight), step_w)
    if float(cfg.jmp_target_weight) != 1.0:
        step_w = torch.where(gt_kind == 1, float(cfg.jmp_target_weight), step_w)
    if traj_weights is not None:
        step_w = step_w * traj_weights.reshape(-1).float().clamp(min=0.0)
    step_w = torch.where(valid, step_w, 0.0)
    w_denom = step_w.sum().clamp(min=1e-6)

    ce_tok = nn_func.cross_entropy(
        flat_logits, flat_tgt, ignore_index=-100, reduction="none"
    )
    total_loss = (ce_tok * step_w).sum() / w_denom

    need_probs = (
        float(cfg.kind_ce_weight) > 0.0 or float(cfg.tap_confusion_penalty) > 0.0
    )
    probs_flat = torch.softmax(flat_logits, dim=-1) if need_probs else None

    if float(cfg.kind_ce_weight) > 0.0:
        assert probs_flat is not None
        kind_probs = torch.matmul(probs_flat, nk_onehot_t)
        gt_kind_p = (
            kind_probs.gather(-1, gt_kind.unsqueeze(-1)).squeeze(-1).clamp(min=1e-9)
        )
        kind_ce = (-torch.log(gt_kind_p) * step_w).sum() / w_denom
        total_loss = total_loss + float(cfg.kind_ce_weight) * kind_ce

    if float(cfg.tap_confusion_penalty) > 0.0:
        assert probs_flat is not None
        tap_prob = probs_flat[:, is_tap_t].sum(dim=-1)
        hs_or_jmp = ((gt_kind == 2) | (gt_kind == 1)) & valid
        conf_w = torch.where(hs_or_jmp, step_w, 0.0)
        tap_pen = (tap_prob * conf_w).sum() / conf_w.sum().clamp(min=1e-6)
        total_loss = total_loss + float(cfg.tap_confusion_penalty) * tap_pen

    if float(cfg.dpo_weight) > 0.0:
        flat_base = base_lp_full.reshape(-1, constants.N_ARROW_CLASSES)
        log_pi_theta = nn_func.log_softmax(flat_logits, dim=-1)
        log_pi_ref = nn_func.log_softmax(flat_base, dim=-1)
        log_ratio = log_pi_theta - log_pi_ref
        r_win = log_ratio.gather(-1, safe_tgt.unsqueeze(-1)).squeeze(-1)

        wrong_kind_mask = arrow_kind_t.unsqueeze(0) != gt_kind.unsqueeze(1)
        if cfg.dpo_tap_neg_only:
            hs_or_jmp_m = (gt_kind == 2) | (gt_kind == 1)
            tap_mask = is_tap_t.unsqueeze(0) & wrong_kind_mask
            neg_mask = torch.where(hs_or_jmp_m.unsqueeze(1), tap_mask, wrong_kind_mask)
        else:
            neg_mask = wrong_kind_mask
        neg_scores = flat_logits.detach().masked_fill(~neg_mask, -1e9)
        neg_idx = neg_scores.argmax(dim=-1)
        r_lose = log_ratio.gather(-1, neg_idx.unsqueeze(-1)).squeeze(-1)

        dpo_tok = -nn_func.logsigmoid(float(cfg.dpo_beta) * (r_win - r_lose))
        dpo_w = torch.full_like(step_w, float(cfg.other_dpo_weight))
        dpo_w = torch.where(gt_kind == 2, float(cfg.hs_dpo_weight), dpo_w)
        dpo_w = torch.where(gt_kind == 1, float(cfg.jmp_dpo_weight), dpo_w)
        if traj_weights is not None:
            dpo_w = dpo_w * traj_weights.reshape(-1).float().clamp(min=0.0)
        dpo_w = torch.where(valid, dpo_w, 0.0)
        dpo_loss = (dpo_tok * dpo_w).sum() / dpo_w.sum().clamp(min=1e-6)
        total_loss = total_loss + float(cfg.dpo_weight) * dpo_loss

    return total_loss
