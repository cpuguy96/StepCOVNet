"""Loss, trajectory weighting, rollout scheduled sampling, and metrics for meta-stacker."""

from __future__ import annotations

import dataclasses
import math

import numpy as np
import torch
from torch.nn import functional as nn_func

from stepcovnet.selection import constants, datasets, hold_state, meta_stacker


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


_ARROW_KIND_NP = np.asarray(constants.ARROW_TO_NOTE_KIND, dtype=np.int64)
_NK_ONEHOT_NP = np.eye(constants.N_NOTE_KINDS, dtype=np.float32)[_ARROW_KIND_NP]
_IS_TAP_NP = (_ARROW_KIND_NP == 0).astype(bool)

_DEV_TABLE_CACHE: dict[str, tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = {}


def _get_device_tables(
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

    digits = constants.ARROW_TO_DIGITS[codes]
    for t in range(n_steps):
        started_panels = np.flatnonzero(digits[t] == 2)
        if started_panels.size == 0:
            continue
        max_span = 1
        for panel in started_panels.tolist():
            span = 1
            for t2 in range(t + 1, n_steps):
                span += 1
                if int(digits[t2, panel]) == 3 or span >= 8:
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
    if not bool(valid.any().item()):
        return flat_logits.sum() * 0.0

    arrow_kind_t, nk_onehot_t, is_tap_t = _get_device_tables(flat_logits.device)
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
        if bool(hs_or_jmp.any().item()):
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
        dpo_denom = dpo_w.sum()
        if float(dpo_denom.item()) > 0.0:
            dpo_loss = (dpo_tok * dpo_w).sum() / dpo_denom.clamp(min=1e-6)
            total_loss = total_loss + float(cfg.dpo_weight) * dpo_loss

    return total_loss


@torch.no_grad()
def build_rollout_chart_item(
    model: meta_stacker.CausalEnsembleMetaStacker,
    per_model_logits: list[np.ndarray],
    chart: datasets.SelectionChart,
    *,
    scheduled_sampling_prob: float,
    rng: np.random.Generator,
    sample_stochastic: bool = False,
    hold_span_bonus: float = 0.0,
) -> dict[str, np.ndarray]:
    """Generate a causal rollout-mixed training item using ``model`` predictions.

    Steps through ``chart`` causally, advancing ``holding`` and ``foot_state``
    from ``model``'s own legal predictions with probability
    ``scheduled_sampling_prob`` and from ground truth otherwise. Any step where
    the ground-truth arrow code is illegal under the diverged rollout hold state
    is masked with ``-100``.

    Args:
        model: Current :class:`CausalEnsembleMetaStacker` in eval mode.
        per_model_logits: List of ``M`` per-chart ``(T, 256)`` logit arrays.
        chart: Ground-truth :class:`SelectionChart`.
        scheduled_sampling_prob: Probability in ``[0.0, 1.0]`` of advancing state
            with the model's predicted action at each step.
        rng: NumPy random generator for scheduled-sampling coin flips.
        sample_stochastic: If True, sample from masked softmax probabilities;
            otherwise take masked argmax.
        hold_span_bonus: Optional hold-span trajectory bonus for target weights.

    Returns:
        Dictionary matching ``train_selection_meta_stacker.py`` item schema with
        rollout-perturbed ``cand_xf``, ``step_xf``, ``cand_valid``, ``targets``,
        and ``traj_weights``.
    """
    n_steps = int(chart.n_steps)
    gt_codes = np.asarray(chart.arrow_codes, dtype=np.int64)
    traj_w = compute_trajectory_step_weights(gt_codes, hold_span_bonus=hold_span_bonus)
    ss_prob = min(max(float(scheduled_sampling_prob), 0.0), 1.0)

    if ss_prob <= 0.0 or n_steps == 0:
        top_idx, base_lp_k, cand_xf, step_xf, cand_valid, base_lp_full = (
            meta_stacker.build_chart_cand_features(
                per_model_logits,
                chart,
                weights=model.weights,
                model_families=model.model_families,
                model_backbones=model.model_backbones,
                use_kind_calibration_features=model.use_kind_calibration_features,
                top_k=model.top_k,
                scores_are_logits=True,
            )
        )
        return {
            "top_idx": top_idx,
            "base_lp_topk": base_lp_k,
            "cand_xf": cand_xf,
            "step_xf": step_xf,
            "cand_valid": cand_valid,
            "base_lp_full": base_lp_full,
            "targets": gt_codes,
            "traj_weights": traj_w,
        }

    was_training = model.training
    model.eval()
    try:
        k_val = max(1, min(int(model.top_k), constants.N_ARROW_CLASSES))
        f_cand = meta_stacker.cand_feature_dim(
            model.n_models,
            use_kind_calibration_features=model.use_kind_calibration_features,
        )
        f_step = meta_stacker.step_feature_dim(
            model.n_models,
            use_kind_calibration_features=model.use_kind_calibration_features,
        )
        top_idx_seq = np.empty((n_steps, k_val), dtype=np.int64)
        base_lp_topk_seq = np.empty((n_steps, k_val), dtype=np.float32)
        cand_xf_seq = np.empty((n_steps, k_val, f_cand), dtype=np.float32)
        step_xf_seq = np.empty((n_steps, f_step), dtype=np.float32)
        cand_valid_seq = np.empty((n_steps, k_val), dtype=bool)
        base_lp_full_seq = np.empty(
            (n_steps, constants.N_ARROW_CLASSES), dtype=np.float32
        )

        holding = np.zeros((constants.N_PANELS,), dtype=np.float32)
        foot_state = hold_state.FootStanceState()
        hidden: torch.Tensor | None = None
        masked_targets = gt_codes.copy()
        device = model.alpha.device
        alpha_f = float(model.alpha.item())

        for t in range(n_steps):
            progress = float(t) / float(max(1, n_steps - 1)) if n_steps > 1 else 0.0
            is_last = t == n_steps - 1
            feats = meta_stacker.build_step_cand_features(
                [m[t] for m in per_model_logits],
                weights=model.weights,
                model_families=model.model_families,
                model_backbones=model.model_backbones,
                use_kind_calibration_features=model.use_kind_calibration_features,
                holding=holding,
                is_last_step=is_last,
                progress=progress,
                delta_beat_prev=float(chart.delta_beat_prev[t]),
                delta_beat_next=float(chart.delta_beat_next[t]),
                difficulty=chart.difficulty,
                foot_state=foot_state,
                step_beat=float(chart.beats[t]),
                step_time_sec=float(chart.times_sec[t]),
                top_k=model.top_k,
                scores_are_logits=True,
            )
            top_idx_seq[t] = feats.top_idx
            base_lp_topk_seq[t] = feats.base_lp_topk
            cand_xf_seq[t] = feats.cand_xf
            step_xf_seq[t] = feats.step_xf
            cand_valid_seq[t] = feats.cand_valid
            base_lp_full_seq[t] = feats.base_lp_full

            legal = hold_state.valid_action_mask(holding, is_last_step=is_last)
            gt_code = int(gt_codes[t])
            if not bool(legal[gt_code]):
                masked_targets[t] = -100

            delta_z, hidden = model.forward_step(
                torch.from_numpy(feats.base_lp_topk[None, :]).to(device),
                torch.from_numpy(feats.cand_xf[None, :, :]).to(device),
                torch.from_numpy(feats.step_xf[None, :]).to(device),
                hidden=hidden,
                cand_valid_mask=torch.from_numpy(feats.cand_valid[None, :]).to(device),
            )
            delta_np = delta_z[0].float().detach().cpu().numpy()
            step_l = (feats.base_lp_full * alpha_f).astype(np.float32, copy=True)
            np.add.at(step_l, feats.top_idx, delta_np.astype(np.float32))

            masked_l = np.where(legal, step_l, -1e9)
            if sample_stochastic:
                shifted = masked_l - float(np.max(masked_l))
                probs = np.exp(shifted)
                p_sum = float(probs.sum())
                if p_sum > 0.0 and np.isfinite(p_sum):
                    pred_code = int(
                        rng.choice(constants.N_ARROW_CLASSES, p=probs / p_sum)
                    )
                else:
                    pred_code = int(np.argmax(masked_l))
            else:
                pred_code = int(np.argmax(masked_l))

            use_pred = float(rng.random()) < ss_prob
            chosen = pred_code if (use_pred or not bool(legal[gt_code])) else gt_code
            holding = hold_state.update_hold_state(holding, chosen)
            foot_state = hold_state.update_foot_stance_state(
                foot_state,
                chosen,
                float(chart.beats[t]),
                float(chart.times_sec[t]),
            )
    finally:
        if was_training:
            model.train()

    return {
        "top_idx": top_idx_seq,
        "base_lp_topk": base_lp_topk_seq,
        "cand_xf": cand_xf_seq,
        "step_xf": step_xf_seq,
        "cand_valid": cand_valid_seq,
        "base_lp_full": base_lp_full_seq,
        "targets": masked_targets,
        "traj_weights": traj_w,
    }


__all__ = [
    "MetaStackerLossConfig",
    "build_rollout_chart_item",
    "compute_logits_metrics",
    "compute_meta_stacker_loss",
    "compute_trajectory_step_weights",
]
