"""Loss, trajectory weighting, Stage-1 jittered rollout, and training for meta-stacker."""

from __future__ import annotations

import collections.abc
import dataclasses
import math
from typing import Any

import numpy as np
import torch
from torch.nn import functional as nn_func

from stepcovnet.selection import constants, datasets, hold_state, meta_stacker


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


_ARROW_KIND_NP = np.asarray(constants.ARROW_TO_NOTE_KIND, dtype=np.int64)
_NK_ONEHOT_NP = np.eye(constants.N_NOTE_KINDS, dtype=np.float32)[_ARROW_KIND_NP]
_IS_TAP_NP = (_ARROW_KIND_NP == 0).astype(bool)
_LOG1P_MAX_BEATS = math.log1p(float(constants.MAX_DELTA_BEATS))
_KIND_CAL_CAND_EXTRA_DIM = 6
_KIND_CAL_STEP_EXTRA_DIM = 15

_DEV_TABLE_CACHE: dict[str, tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = {}
_ROLLOUT_LUT_CACHE: dict[str, tuple[torch.Tensor, torch.Tensor]] = {}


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


def _get_rollout_device_luts(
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


def _estimate_local_beats_per_sec(
    times_sec: np.ndarray,
    beats: np.ndarray,
    bpm: float,
) -> np.ndarray:
    """Estimate local beats-per-second tempo at each chart step."""
    n_steps = int(times_sec.shape[0])
    bps_fallback = max(float(bpm), 1.0) / 60.0
    local_bps = np.full((n_steps,), bps_fallback, dtype=np.float64)
    if n_steps >= 2:
        dt_fwd = float(times_sec[1] - times_sec[0])
        db_fwd = float(beats[1] - beats[0])
        if dt_fwd > 1e-6 and db_fwd > 0.0:
            local_bps[0] = db_fwd / dt_fwd
        dt_bwd = float(times_sec[-1] - times_sec[-2])
        db_bwd = float(beats[-1] - beats[-2])
        if dt_bwd > 1e-6 and db_bwd > 0.0:
            local_bps[-1] = db_bwd / dt_bwd
    if n_steps >= 3:
        dt_mid = times_sec[2:] - times_sec[:-2]
        db_mid = beats[2:] - beats[:-2]
        valid_mid = (dt_mid > 1e-6) & (db_mid > 0.0)
        local_bps[1:-1] = np.where(
            valid_mid, db_mid / np.maximum(dt_mid, 1e-6), bps_fallback
        )
    return local_bps


def _apply_stage1_chart_jitter_with_map(
    per_model_logits: collections.abc.Sequence[np.ndarray],
    chart: datasets.SelectionChart,
    *,
    jitter_cfg: Stage1JitterConfig | None,
    rng: np.random.Generator,
) -> tuple[
    list[np.ndarray],
    datasets.SelectionChart,
    bool,
    np.ndarray | None,
    np.ndarray,
    bool,
]:
    """Perturb chart timings/onsets and return index maps for static feature reuse.

    Args:
        per_model_logits: Sequence of ``M`` per-chart ``(T, 256)`` logit arrays.
        chart: Ground-truth :class:`SelectionChart`.
        jitter_cfg: Optional :class:`Stage1JitterConfig` controlling perturbations.
        rng: NumPy random generator for deterministic sampling.

    Returns:
        Tuple ``(logits_list, eff_chart, has_structural_changes, keep_idx,
        ins_out_idx, jittered_dt)`` where ``keep_idx`` maps kept output positions
        back to original step indices (``None`` when unchanged) and ``ins_out_idx``
        lists inserted step indices in the output chart.
    """
    n_steps = int(chart.n_steps)
    if jitter_cfg is None or not jitter_cfg.is_active or n_steps == 0:
        return (
            [np.asarray(m) for m in per_model_logits],
            chart,
            False,
            None,
            np.empty((0,), dtype=np.int64),
            False,
        )

    logits_list = [np.asarray(m, dtype=np.float32) for m in per_model_logits]
    times_sec = np.asarray(chart.times_sec, dtype=np.float64).copy()
    beats = np.asarray(chart.beats, dtype=np.float64).copy()
    codes = np.asarray(chart.arrow_codes, dtype=np.int64).copy()

    dropped_any = False
    keep_idx: np.ndarray | None = None
    drop_p = float(jitter_cfg.onset_drop_prob)
    if drop_p > 0.0 and n_steps > 1:
        keep_mask = rng.random(n_steps) >= drop_p
        if not bool(np.any(keep_mask)):
            keep_mask[int(rng.integers(n_steps))] = True
        if not bool(np.all(keep_mask)):
            dropped_any = True
            keep_idx = np.flatnonzero(keep_mask)
            times_sec = times_sec[keep_idx]
            beats = beats[keep_idx]
            codes = codes[keep_idx]
            logits_list = [m[keep_idx] for m in logits_list]

    inserted_any = False
    ins_out_idx = np.empty((0,), dtype=np.int64)
    insert_p = float(jitter_cfg.onset_insert_prob)
    n_cur = int(codes.shape[0])
    if insert_p > 0.0 and n_cur >= 2:
        dt_gaps = np.diff(times_sec)
        db_gaps = np.diff(beats)
        ins_mask = (
            (rng.random(n_cur - 1) < insert_p) & (dt_gaps > 1e-4) & (db_gaps > 1e-4)
        )
        if bool(np.any(ins_mask)):
            inserted_any = True
            n_models = len(logits_list)
            noise_std = float(jitter_cfg.insert_logit_noise_std)
            ins_idx = np.flatnonzero(ins_mask)
            k_ins = int(ins_idx.shape[0])
            u = rng.uniform(0.25, 0.75, size=(k_ins,))
            ins_times = times_sec[ins_idx] + u * dt_gaps[ins_idx]
            ins_beats = beats[ins_idx] + u * db_gaps[ins_idx]
            src_idx = np.where(u < 0.5, ins_idx, ins_idx + 1)

            n_out = n_cur + k_ins
            ins_out_idx = ins_idx + 1 + np.arange(k_ins, dtype=np.int64)
            is_ins = np.zeros((n_out,), dtype=bool)
            is_ins[ins_out_idx] = True
            orig_mask = ~is_ins

            out_times = np.empty((n_out,), dtype=np.float64)
            out_times[orig_mask] = times_sec
            out_times[ins_out_idx] = ins_times
            times_sec = out_times

            out_beats = np.empty((n_out,), dtype=np.float64)
            out_beats[orig_mask] = beats
            out_beats[ins_out_idx] = ins_beats
            beats = out_beats

            out_codes = np.empty((n_out,), dtype=np.int64)
            out_codes[orig_mask] = codes
            out_codes[ins_out_idx] = -100
            codes = out_codes

            stacked = np.stack(logits_list, axis=0)
            out_logits = np.empty(
                (n_models, n_out, constants.N_ARROW_CLASSES), dtype=np.float32
            )
            out_logits[:, orig_mask, :] = stacked
            ins_vecs = stacked[:, src_idx, :]
            if noise_std > 0.0:
                ins_vecs = ins_vecs + rng.normal(
                    0.0, noise_std, size=ins_vecs.shape
                ).astype(np.float32)
            out_logits[:, ins_out_idx, :] = ins_vecs
            logits_list = [out_logits[m_i] for m_i in range(n_models)]
            if keep_idx is None:
                keep_idx = np.arange(n_cur, dtype=np.int64)

    n_eff = int(codes.shape[0])
    dt_jitter = float(jitter_cfg.dt_jitter_sec)
    jittered_dt = False
    if dt_jitter > 0.0 and n_eff >= 1:
        jittered_dt = True
        local_bps = _estimate_local_beats_per_sec(times_sec, beats, chart.bpm)
        eps_sec = np.clip(
            rng.normal(0.0, dt_jitter, size=(n_eff,)),
            -3.0 * dt_jitter,
            3.0 * dt_jitter,
        )
        times_sec = np.maximum.accumulate(np.maximum(0.0, times_sec + eps_sec))
        beats = np.maximum.accumulate(beats + eps_sec * local_bps)

    if not (dropped_any or inserted_any or jittered_dt):
        return logits_list, chart, False, None, ins_out_idx, False

    delta_prev = np.zeros((n_eff,), dtype=np.float32)
    delta_next = np.zeros((n_eff,), dtype=np.float32)
    if n_eff > 1:
        diffs = np.clip(np.diff(beats), 0.0, float(constants.MAX_DELTA_BEATS)).astype(
            np.float32
        )
        delta_prev[1:] = diffs
        delta_next[:-1] = diffs
    beat_phase = np.mod(beats, 1.0).astype(np.float32)
    eff_chart = dataclasses.replace(
        chart,
        times_sec=times_sec,
        beats=beats,
        arrow_codes=codes,
        delta_beat_prev=delta_prev,
        delta_beat_next=delta_next,
        beat_phase=beat_phase,
        hold_states=np.zeros((n_eff, constants.N_PANELS), dtype=np.float32),
        panel_recency=None,
        foot_stance=None,
    )
    return (
        logits_list,
        eff_chart,
        (dropped_any or inserted_any),
        keep_idx,
        ins_out_idx,
        jittered_dt,
    )


def apply_stage1_chart_jitter(
    per_model_logits: collections.abc.Sequence[np.ndarray],
    chart: datasets.SelectionChart,
    *,
    jitter_cfg: Stage1JitterConfig | None,
    rng: np.random.Generator,
) -> tuple[list[np.ndarray], datasets.SelectionChart, bool]:
    """Perturb chart timings and simulate Stage-1 onset drops/insertions.

    When ``jitter_cfg`` is ``None`` or inactive, returns the inputs unchanged
    without drawing from ``rng``. Inserted spurious onsets receive target
    ``-100`` and neighbor-copied logits with optional Gaussian noise; all
    ``delta_beat_prev``, ``delta_beat_next``, and ``beat_phase`` fields are
    recomputed from the perturbed beat sequence.

    Args:
        per_model_logits: Sequence of ``M`` per-chart ``(T, 256)`` logit arrays.
        chart: Ground-truth :class:`SelectionChart`.
        jitter_cfg: Optional :class:`Stage1JitterConfig` controlling perturbations.
        rng: NumPy random generator for deterministic sampling.

    Returns:
        Tuple ``(jittered_logits, jittered_chart, has_structural_changes)``
        where ``has_structural_changes`` is True when onsets were dropped or
        inserted.
    """
    eff_logits, eff_chart, has_struct, _, _, _ = _apply_stage1_chart_jitter_with_map(
        per_model_logits,
        chart,
        jitter_cfg=jitter_cfg,
        rng=rng,
    )
    return eff_logits, eff_chart, has_struct


@dataclasses.dataclass(frozen=True)
class _RolloutChartSpec:
    """Prepared per-chart payload for batched causal scheduled-sampling rollout."""

    static: meta_stacker.ChartStaticMetaFeatures
    chart: datasets.SelectionChart
    gt_codes: np.ndarray
    traj_w: np.ndarray
    use_pred_mask: np.ndarray


def _top_w_from_base_lp_topk(base_lp_topk: np.ndarray) -> np.ndarray:
    """Compute float32 candidate softmax weights from ``(T, K)`` base log-probs."""
    arr = np.asarray(base_lp_topk, dtype=np.float64)
    if arr.shape[0] == 0:
        return np.zeros_like(arr, dtype=np.float32)
    w = np.exp(arr - np.max(arr, axis=-1, keepdims=True))
    w /= np.maximum(np.sum(w, axis=-1, keepdims=True), 1e-12)
    return w.astype(np.float32)


def _refresh_timing_scalars(
    step_xf: np.ndarray,
    eff_chart: datasets.SelectionChart,
    *,
    update_progress: bool,
) -> None:
    """Update ``progress``, ``delta_beat_prev``, and ``delta_beat_next`` columns."""
    n_eff = int(eff_chart.n_steps)
    if n_eff == 0:
        return
    if update_progress:
        step_xf[:, 0] = (
            np.arange(n_eff, dtype=np.float32) / float(max(1, n_eff - 1))
            if n_eff > 1
            else np.zeros((1,), dtype=np.float32)
        )
    step_xf[:, 10] = (
        np.log1p(
            np.clip(
                np.asarray(eff_chart.delta_beat_prev, dtype=np.float64),
                0.0,
                float(constants.MAX_DELTA_BEATS),
            )
        )
        / _LOG1P_MAX_BEATS
    ).astype(np.float32)
    step_xf[:, 11] = (
        np.log1p(
            np.clip(
                np.asarray(eff_chart.delta_beat_next, dtype=np.float64),
                0.0,
                float(constants.MAX_DELTA_BEATS),
            )
        )
        / _LOG1P_MAX_BEATS
    ).astype(np.float32)


def _build_static_from_cached_item(
    item: dict[str, Any],
    cached_top_w: np.ndarray,
    eff_logits: list[np.ndarray],
    eff_chart: datasets.SelectionChart,
    *,
    model: meta_stacker.CausalEnsembleMetaStacker,
    keep_idx: np.ndarray | None,
    ins_out_idx: np.ndarray,
    jittered_dt: bool,
) -> meta_stacker.ChartStaticMetaFeatures:
    """Reuse precomputed chart static features for kept rows across jitter draws."""
    n_eff = int(eff_chart.n_steps)
    if keep_idx is None and ins_out_idx.size == 0:
        step_xf = item["step_xf"].copy() if jittered_dt else item["step_xf"]
        if jittered_dt:
            _refresh_timing_scalars(step_xf, eff_chart, update_progress=False)
        return meta_stacker.ChartStaticMetaFeatures(
            top_idx=item["top_idx"],
            base_lp_topk=item["base_lp_topk"],
            cand_xf=item["cand_xf"],
            step_xf=step_xf,
            base_lp_full=item["base_lp_full"],
            top_w=cached_top_w,
        )

    assert keep_idx is not None
    if ins_out_idx.size == 0:
        step_xf = item["step_xf"][keep_idx].copy()
        _refresh_timing_scalars(step_xf, eff_chart, update_progress=True)
        return meta_stacker.ChartStaticMetaFeatures(
            top_idx=item["top_idx"][keep_idx],
            base_lp_topk=item["base_lp_topk"][keep_idx],
            cand_xf=item["cand_xf"][keep_idx],
            step_xf=step_xf,
            base_lp_full=item["base_lp_full"][keep_idx],
            top_w=cached_top_w[keep_idx],
        )

    ins_chart = dataclasses.replace(
        eff_chart,
        times_sec=eff_chart.times_sec[ins_out_idx],
        beats=eff_chart.beats[ins_out_idx],
        arrow_codes=eff_chart.arrow_codes[ins_out_idx],
        delta_beat_prev=eff_chart.delta_beat_prev[ins_out_idx],
        delta_beat_next=eff_chart.delta_beat_next[ins_out_idx],
        beat_phase=eff_chart.beat_phase[ins_out_idx],
        hold_states=np.zeros(
            (int(ins_out_idx.shape[0]), constants.N_PANELS), dtype=np.float32
        ),
        panel_recency=None,
        foot_stance=None,
    )
    ins_static = meta_stacker.build_chart_static_features(
        [m[ins_out_idx] for m in eff_logits],
        ins_chart,
        weights=model.weights,
        model_families=model.model_families,
        model_backbones=model.model_backbones,
        use_kind_calibration_features=model.use_kind_calibration_features,
        top_k=model.top_k,
        scores_are_logits=True,
    )

    is_ins = np.zeros((n_eff,), dtype=bool)
    is_ins[ins_out_idx] = True
    orig_mask = ~is_ins

    k_val = int(ins_static.top_idx.shape[1])
    f_cand = int(ins_static.cand_xf.shape[2])
    f_step = int(ins_static.step_xf.shape[1])

    top_idx = np.empty((n_eff, k_val), dtype=np.int64)
    top_idx[orig_mask] = item["top_idx"][keep_idx]
    top_idx[ins_out_idx] = ins_static.top_idx

    base_lp_topk = np.empty((n_eff, k_val), dtype=np.float32)
    base_lp_topk[orig_mask] = item["base_lp_topk"][keep_idx]
    base_lp_topk[ins_out_idx] = ins_static.base_lp_topk

    cand_xf = np.empty((n_eff, k_val, f_cand), dtype=np.float32)
    cand_xf[orig_mask] = item["cand_xf"][keep_idx]
    cand_xf[ins_out_idx] = ins_static.cand_xf

    step_xf = np.empty((n_eff, f_step), dtype=np.float32)
    step_xf[orig_mask] = item["step_xf"][keep_idx]
    step_xf[ins_out_idx] = ins_static.step_xf
    _refresh_timing_scalars(step_xf, eff_chart, update_progress=True)

    base_lp_full = np.empty((n_eff, constants.N_ARROW_CLASSES), dtype=np.float32)
    base_lp_full[orig_mask] = item["base_lp_full"][keep_idx]
    base_lp_full[ins_out_idx] = ins_static.base_lp_full

    top_w = np.empty((n_eff, k_val), dtype=np.float32)
    top_w[orig_mask] = cached_top_w[keep_idx]
    top_w[ins_out_idx] = ins_static.top_w

    return meta_stacker.ChartStaticMetaFeatures(
        top_idx=top_idx,
        base_lp_topk=base_lp_topk,
        cand_xf=cand_xf,
        step_xf=step_xf,
        base_lp_full=base_lp_full,
        top_w=top_w,
    )


def _refresh_gt_dynamic_features(
    static: meta_stacker.ChartStaticMetaFeatures,
    eff_chart: datasets.SelectionChart,
    gt_codes: np.ndarray,
    traj_w: np.ndarray,
    *,
    n_models: int,
    use_kind_calibration_features: bool,
) -> dict[str, np.ndarray]:
    """Refresh GT ``cand_valid``, ``crossed_k``, and ``hold_vec`` without model rollout."""
    n_steps = int(eff_chart.n_steps)
    k_val = int(static.top_idx.shape[1])
    cand_xf = static.cand_xf.copy()
    step_xf = static.step_xf.copy()
    cand_valid = np.empty((n_steps, k_val), dtype=bool)

    valid_col = 3 * n_models + 19
    crossed_col = 3 * n_models + 20
    f_cand = int(cand_xf.shape[-1])
    pool_mean_off = 21 + (
        _KIND_CAL_STEP_EXTRA_DIM if use_kind_calibration_features else 0
    )
    pool_std_off = pool_mean_off + f_cand

    valid_lut = hold_state.valid_action_mask_table()
    hold_vec_lut = hold_state.hold_bits_vec_table()
    hold_next_lut = hold_state.hold_bits_next_table()

    hold_bits = 0
    foot_state = hold_state.FootStanceState()
    beats_arr = np.asarray(eff_chart.beats, dtype=np.float64)
    times_arr = np.asarray(eff_chart.times_sec, dtype=np.float64)

    for t in range(n_steps):
        t_idx_row = static.top_idx[t]
        is_last_i = 1 if t == n_steps - 1 else 0
        c_valid = valid_lut[hold_bits, is_last_i, 0, t_idx_row]
        cand_valid[t] = c_valid
        cand_xf[t, :, valid_col] = c_valid
        b_val = float(beats_arr[t])
        t_val = float(times_arr[t])
        cand_xf[t, :, crossed_col] = meta_stacker.step_crossed_row(
            foot_state, b_val, t_val
        )[t_idx_row]
        step_xf[t, 12:16] = hold_vec_lut[hold_bits]

        code = int(gt_codes[t])
        if 0 <= code < constants.N_ARROW_CLASSES:
            hold_bits = int(hold_next_lut[hold_bits, code])
        foot_state = hold_state.update_foot_stance_state(foot_state, code, b_val, t_val)

    top_w_f64 = static.top_w.astype(np.float64)[:, :, None]
    dyn_2 = cand_xf[:, :, valid_col : crossed_col + 1].astype(np.float64)
    dyn_mean = np.sum(top_w_f64 * dyn_2, axis=1)
    dyn_var = np.sum(top_w_f64 * (dyn_2 - dyn_mean[:, None, :]) ** 2, axis=1)
    dyn_std = np.sqrt(np.maximum(dyn_var, 0.0) + 1e-6)
    step_xf[:, pool_mean_off + valid_col : pool_mean_off + crossed_col + 1] = (
        dyn_mean.astype(np.float32)
    )
    step_xf[:, pool_std_off + valid_col : pool_std_off + crossed_col + 1] = (
        dyn_std.astype(np.float32)
    )

    return {
        "top_idx": static.top_idx,
        "base_lp_topk": static.base_lp_topk,
        "cand_xf": cand_xf,
        "step_xf": step_xf,
        "cand_valid": cand_valid,
        "base_lp_full": static.base_lp_full,
        "targets": gt_codes,
        "traj_weights": traj_w,
    }


@torch.no_grad()
def _run_batched_rollout(
    model: meta_stacker.CausalEnsembleMetaStacker,
    specs: collections.abc.Sequence[_RolloutChartSpec],
    *,
    sample_stochastic: bool,
    rng: np.random.Generator,
    return_cpu: bool,
) -> list[dict[str, Any]]:
    """Run batched causal scheduled-sampling rollout over ``specs`` on ``model.device``.

    Args:
        model: Meta-stacker module (switched to eval for the duration of rollout).
        specs: Prepared per-chart static features and sampling masks.
        sample_stochastic: Sample rollout actions stochastically vs argmax.
        rng: NumPy random generator used when ``sample_stochastic`` is True.
        return_cpu: Return NumPy arrays on CPU when True, or device tensors when False.

    Returns:
        List of rolled-out item dictionaries aligned with ``specs``.
    """
    b_tot = len(specs)
    if b_tot == 0:
        return []

    order = sorted(
        range(b_tot),
        key=lambda idx: int(specs[idx].gt_codes.shape[0]),
        reverse=True,
    )
    lengths = [int(specs[idx].gt_codes.shape[0]) for idx in order]
    t_max = lengths[0]
    k_val = int(specs[order[0]].static.top_idx.shape[1])
    f_cand = int(specs[order[0]].static.cand_xf.shape[2])
    f_step = int(specs[order[0]].static.step_xf.shape[1])
    device = model.alpha.device

    b_top_idx_np = np.zeros((b_tot, t_max, k_val), dtype=np.int64)
    b_base_k_np = np.zeros((b_tot, t_max, k_val), dtype=np.float32)
    b_cand_np = np.zeros((b_tot, t_max, k_val, f_cand), dtype=np.float32)
    b_step_np = np.zeros((b_tot, t_max, f_step), dtype=np.float32)
    b_base_full_np = np.zeros(
        (b_tot, t_max, constants.N_ARROW_CLASSES), dtype=np.float32
    )
    b_top_w_np = np.zeros((b_tot, t_max, k_val), dtype=np.float32)

    for r_i, orig_idx in enumerate(order):
        ln = lengths[r_i]
        if ln == 0:
            continue
        st = specs[orig_idx].static
        b_top_idx_np[r_i, :ln] = st.top_idx
        b_base_k_np[r_i, :ln] = st.base_lp_topk
        b_cand_np[r_i, :ln] = st.cand_xf
        b_step_np[r_i, :ln] = st.step_xf
        b_base_full_np[r_i, :ln] = st.base_lp_full
        b_top_w_np[r_i, :ln] = st.top_w

    b_top_idx_gpu = torch.from_numpy(b_top_idx_np).to(device)
    b_base_k_gpu = torch.from_numpy(b_base_k_np).to(device)
    b_cand_gpu = torch.from_numpy(b_cand_np).to(device)
    b_step_gpu = torch.from_numpy(b_step_np).to(device)
    b_base_full_gpu = torch.from_numpy(b_base_full_np).to(device)
    b_top_w_gpu = torch.from_numpy(b_top_w_np).to(device)
    b_cand_valid_gpu = torch.zeros(
        (b_tot, t_max, k_val), dtype=torch.bool, device=device
    )

    valid_lut_gpu, hold_vec_lut_gpu = _get_rollout_device_luts(device)
    valid_lut_cpu = hold_state.valid_action_mask_table()
    hold_next_lut_cpu = hold_state.hold_bits_next_table()

    hold_bits_arr = [0] * b_tot
    foot_states = [hold_state.FootStanceState() for _ in range(b_tot)]
    masked_targets = [specs[idx].gt_codes.copy() for idx in order]
    beats_list = [np.asarray(specs[idx].chart.beats, dtype=np.float64) for idx in order]
    times_list = [
        np.asarray(specs[idx].chart.times_sec, dtype=np.float64) for idx in order
    ]
    top_idx_list = [specs[idx].static.top_idx for idx in order]
    gt_list = [specs[idx].gt_codes for idx in order]
    use_pred_list = [specs[idx].use_pred_mask for idx in order]

    n_models = model.n_models
    valid_col = 3 * n_models + 19
    crossed_col = 3 * n_models + 20
    pool_mean_off = 21 + (
        _KIND_CAL_STEP_EXTRA_DIM if model.use_kind_calibration_features else 0
    )
    pool_std_off = pool_mean_off + f_cand

    crossed_k_buf = np.empty((b_tot, k_val), dtype=np.float32)
    hold_bits_buf = np.empty((b_tot,), dtype=np.int64)
    is_last_buf = np.empty((b_tot,), dtype=np.int64)
    gt_legal_flags = [False] * b_tot

    was_training = model.training
    model.eval()
    try:
        alpha_f = float(model.alpha.item())
        hidden: torch.Tensor | None = None
        b_act = b_tot
        prev_b_act = b_tot
        for t in range(t_max):
            while b_act > 0 and lengths[b_act - 1] <= t:
                b_act -= 1
            if b_act == 0:
                break
            if hidden is not None and b_act < prev_b_act:
                hidden = hidden[:, :b_act, :]
            prev_b_act = b_act

            for r_i in range(b_act):
                hb = hold_bits_arr[r_i]
                is_last_i = 1 if t == lengths[r_i] - 1 else 0
                hold_bits_buf[r_i] = hb
                is_last_buf[r_i] = is_last_i
                b_val = float(beats_list[r_i][t])
                t_val = float(times_list[r_i][t])
                crossed_k_buf[r_i] = meta_stacker.step_crossed_row(
                    foot_states[r_i], b_val, t_val
                )[top_idx_list[r_i][t]]
                gt_c = int(gt_list[r_i][t])
                gt_ok = 0 <= gt_c < constants.N_ARROW_CLASSES and bool(
                    valid_lut_cpu[hb, is_last_i, 0, gt_c]
                )
                gt_legal_flags[r_i] = gt_ok
                if not gt_ok:
                    masked_targets[r_i][t] = -100

            hb_t = torch.from_numpy(hold_bits_buf[:b_act]).to(device)
            il_t = torch.from_numpy(is_last_buf[:b_act]).to(device)
            crossed_k_t = torch.from_numpy(crossed_k_buf[:b_act]).to(device)

            legal_t = valid_lut_gpu[hb_t, il_t]
            top_idx_t = b_top_idx_gpu[:b_act, t]
            cand_valid_t = torch.gather(legal_t, -1, top_idx_t)
            b_cand_valid_gpu[:b_act, t] = cand_valid_t

            cand_step = b_cand_gpu[:b_act, t]
            cand_step[:, :, valid_col] = cand_valid_t.float()
            cand_step[:, :, crossed_col] = crossed_k_t

            dyn_2 = cand_step[:, :, valid_col : crossed_col + 1]
            tw_t = b_top_w_gpu[:b_act, t].unsqueeze(-1)
            p_mean = (tw_t * dyn_2).sum(dim=1)
            p_var = (tw_t * (dyn_2 - p_mean.unsqueeze(1)) ** 2).sum(dim=1)
            p_std = torch.sqrt(p_var.clamp(min=0.0) + 1e-6)

            step_step = b_step_gpu[:b_act, t]
            step_step[:, 12:16] = hold_vec_lut_gpu[hb_t]
            step_step[
                :, pool_mean_off + valid_col : pool_mean_off + crossed_col + 1
            ] = p_mean
            step_step[:, pool_std_off + valid_col : pool_std_off + crossed_col + 1] = (
                p_std
            )

            delta_z, hidden = model.forward_step(
                b_base_k_gpu[:b_act, t],
                cand_step,
                step_step,
                hidden=hidden,
                cand_valid_mask=cand_valid_t,
            )
            step_l = b_base_full_gpu[:b_act, t] * alpha_f
            step_l = step_l.scatter_add(-1, top_idx_t, delta_z)
            masked_l = step_l.masked_fill(~legal_t, -1e9)

            if sample_stochastic:
                masked_np = masked_l.float().detach().cpu().numpy()
                pred_codes: list[int] = []
                for r_i in range(b_act):
                    row_l = masked_np[r_i]
                    shifted = row_l - float(np.max(row_l))
                    probs = np.exp(shifted)
                    p_sum = float(probs.sum())
                    if p_sum > 0.0 and np.isfinite(p_sum):
                        pred_codes.append(
                            int(rng.choice(constants.N_ARROW_CLASSES, p=probs / p_sum))
                        )
                    else:
                        pred_codes.append(int(np.argmax(row_l)))
            else:
                pred_codes = [int(c) for c in masked_l.argmax(dim=-1).tolist()]

            for r_i in range(b_act):
                chosen = (
                    pred_codes[r_i]
                    if (bool(use_pred_list[r_i][t]) or not gt_legal_flags[r_i])
                    else int(gt_list[r_i][t])
                )
                if 0 <= chosen < constants.N_ARROW_CLASSES:
                    hold_bits_arr[r_i] = int(
                        hold_next_lut_cpu[hold_bits_arr[r_i], chosen]
                    )
                foot_states[r_i] = hold_state.update_foot_stance_state(
                    foot_states[r_i],
                    chosen,
                    float(beats_list[r_i][t]),
                    float(times_list[r_i][t]),
                )
    finally:
        if was_training:
            model.train()

    results: list[dict[str, Any]] = [{} for _ in range(b_tot)]
    if return_cpu:
        top_idx_out = b_top_idx_gpu.detach().cpu().numpy()
        base_k_out = b_base_k_gpu.detach().cpu().numpy()
        cand_out = b_cand_gpu.detach().cpu().numpy()
        step_out = b_step_gpu.detach().cpu().numpy()
        valid_out = b_cand_valid_gpu.detach().cpu().numpy()
        base_full_out = b_base_full_gpu.detach().cpu().numpy()
        for r_i, orig_idx in enumerate(order):
            ln = lengths[r_i]
            results[orig_idx] = {
                "top_idx": top_idx_out[r_i, :ln].copy(),
                "base_lp_topk": base_k_out[r_i, :ln].copy(),
                "cand_xf": cand_out[r_i, :ln].copy(),
                "step_xf": step_out[r_i, :ln].copy(),
                "cand_valid": valid_out[r_i, :ln].copy(),
                "base_lp_full": base_full_out[r_i, :ln].copy(),
                "targets": masked_targets[r_i],
                "traj_weights": specs[orig_idx].traj_w,
            }
    else:
        for r_i, orig_idx in enumerate(order):
            ln = lengths[r_i]
            results[orig_idx] = {
                "top_idx": b_top_idx_gpu[r_i, :ln],
                "base_lp_topk": b_base_k_gpu[r_i, :ln],
                "cand_xf": b_cand_gpu[r_i, :ln],
                "step_xf": b_step_gpu[r_i, :ln],
                "cand_valid": b_cand_valid_gpu[r_i, :ln],
                "base_lp_full": b_base_full_gpu[r_i, :ln],
                "targets": torch.from_numpy(masked_targets[r_i]).to(
                    device=device, dtype=torch.long
                ),
                "traj_weights": torch.from_numpy(
                    np.asarray(specs[orig_idx].traj_w, dtype=np.float32)
                ).to(device=device),
            }
    return results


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
    stage1_jitter_cfg: Stage1JitterConfig | None = None,
) -> dict[str, np.ndarray]:
    """Generate a causal rollout-mixed training item using ``model`` predictions.

    Optionally perturbs onset timings and drops/inserts onsets via
    ``stage1_jitter_cfg``, then steps causally, advancing ``holding`` and
    ``foot_state`` from ``model``'s own legal predictions with probability
    ``scheduled_sampling_prob`` and from ground truth otherwise. Any step where
    the ground-truth arrow code is missing (``-100``) or illegal under the
    rollout hold state is masked with ``-100``.

    Args:
        model: Current :class:`CausalEnsembleMetaStacker` in eval mode.
        per_model_logits: List of ``M`` per-chart ``(T, 256)`` logit arrays.
        chart: Ground-truth :class:`SelectionChart`.
        scheduled_sampling_prob: Probability in ``[0.0, 1.0]`` of advancing state
            with the model's predicted action at each step.
        rng: NumPy random generator for jitter and scheduled-sampling draws.
        sample_stochastic: If True, sample from masked softmax probabilities;
            otherwise take masked argmax.
        hold_span_bonus: Optional hold-span trajectory bonus for target weights.
        stage1_jitter_cfg: Optional Stage-1 timing/onset perturbation config.

    Returns:
        Dictionary matching ``train_selection_meta_stacker.py`` item schema with
        rollout-perturbed ``cand_xf``, ``step_xf``, ``cand_valid``, ``targets``,
        and ``traj_weights``.
    """
    eff_logits, eff_chart, has_structural_changes = apply_stage1_chart_jitter(
        per_model_logits,
        chart,
        jitter_cfg=stage1_jitter_cfg,
        rng=rng,
    )
    n_steps = int(eff_chart.n_steps)
    gt_codes = np.asarray(eff_chart.arrow_codes, dtype=np.int64)
    traj_w = compute_trajectory_step_weights(gt_codes, hold_span_bonus=hold_span_bonus)
    ss_prob = min(max(float(scheduled_sampling_prob), 0.0), 1.0)
    has_invalid_gt = bool(
        np.any((gt_codes < 0) | (gt_codes >= constants.N_ARROW_CLASSES))
    )

    if n_steps == 0 or (
        ss_prob <= 0.0 and not has_structural_changes and not has_invalid_gt
    ):
        top_idx, base_lp_k, cand_xf, step_xf, cand_valid, base_lp_full = (
            meta_stacker.build_chart_cand_features(
                eff_logits,
                eff_chart,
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

    static = meta_stacker.build_chart_static_features(
        eff_logits,
        eff_chart,
        weights=model.weights,
        model_families=model.model_families,
        model_backbones=model.model_backbones,
        use_kind_calibration_features=model.use_kind_calibration_features,
        top_k=model.top_k,
        scores_are_logits=True,
    )
    use_pred_mask = (
        rng.random(n_steps) < ss_prob
        if ss_prob > 0.0
        else np.zeros((n_steps,), dtype=bool)
    )
    return _run_batched_rollout(
        model,
        [
            _RolloutChartSpec(
                static=static,
                chart=eff_chart,
                gt_codes=gt_codes,
                traj_w=traj_w,
                use_pred_mask=use_pred_mask,
            )
        ],
        sample_stochastic=sample_stochastic,
        rng=rng,
        return_cpu=True,
    )[0]


def pack_meta_stacker_batches(
    items: collections.abc.Sequence[dict[str, Any]],
    *,
    top_k: int,
    f_cand: int,
    f_step: int,
    eff_bs: int,
    device: torch.device,
) -> list[tuple[torch.Tensor, ...]]:
    """Pack length-sorted chart items into padded mini-batch tensor tuples.

    Args:
        items: Sequence of per-chart feature/target dictionaries.
        top_k: Candidate slate size ``K``.
        f_cand: Candidate feature dimension.
        f_step: Step feature dimension.
        eff_bs: Mini-batch size in charts.
        device: Target PyTorch device.

    Returns:
        List of 8-tuples ``(base_k, cand, step, valid, base_full, top_idx, tgt, tw)``.
    """
    tr_sorted = sorted(items, key=lambda it: int(it["targets"].shape[0]))
    batches = [tr_sorted[i : i + eff_bs] for i in range(0, len(tr_sorted), eff_bs)]
    prebuilt: list[tuple[torch.Tensor, ...]] = []
    for grp in batches:
        bsz = len(grp)
        t_max = max(int(it["targets"].shape[0]) for it in grp)
        b_base_k = np.zeros((bsz, t_max, top_k), dtype=np.float32)
        b_cand = np.zeros((bsz, t_max, top_k, f_cand), dtype=np.float32)
        b_step = np.zeros((bsz, t_max, f_step), dtype=np.float32)
        b_valid = np.ones((bsz, t_max, top_k), dtype=bool)
        b_base_full = np.zeros(
            (bsz, t_max, constants.N_ARROW_CLASSES), dtype=np.float32
        )
        b_top_idx = np.zeros((bsz, t_max, top_k), dtype=np.int64)
        b_tgt = np.full((bsz, t_max), -100, dtype=np.int64)
        b_tw = np.ones((bsz, t_max), dtype=np.float32)
        for r_i, it in enumerate(grp):
            ln = int(it["targets"].shape[0])
            b_base_k[r_i, :ln] = it["base_lp_topk"]
            b_cand[r_i, :ln] = it["cand_xf"]
            b_step[r_i, :ln] = it["step_xf"]
            b_valid[r_i, :ln] = it["cand_valid"]
            b_base_full[r_i, :ln] = it["base_lp_full"]
            b_top_idx[r_i, :ln] = it["top_idx"]
            b_tgt[r_i, :ln] = it["targets"]
            if "traj_weights" in it:
                b_tw[r_i, :ln] = it["traj_weights"]
        prebuilt.append(
            (
                torch.from_numpy(b_base_k).to(device),
                torch.from_numpy(b_cand).to(device),
                torch.from_numpy(b_step).to(device),
                torch.from_numpy(b_valid).to(device),
                torch.from_numpy(b_base_full).to(device),
                torch.from_numpy(b_top_idx).to(device),
                torch.from_numpy(b_tgt).to(device),
                torch.from_numpy(b_tw).to(device),
            )
        )
    return prebuilt


def _pack_gpu_batches(
    gpu_items: collections.abc.Sequence[dict[str, torch.Tensor]],
    *,
    top_k: int,
    f_cand: int,
    f_step: int,
    eff_bs: int,
    device: torch.device,
) -> list[tuple[torch.Tensor, ...]]:
    """Pack pre-staged ``device`` chart tensor dicts into padded mini-batch tuples."""
    tr_sorted = sorted(gpu_items, key=lambda it: int(it["targets"].shape[0]))
    batches = [tr_sorted[i : i + eff_bs] for i in range(0, len(tr_sorted), eff_bs)]
    prebuilt: list[tuple[torch.Tensor, ...]] = []
    for grp in batches:
        bsz = len(grp)
        t_max = max(int(it["targets"].shape[0]) for it in grp)
        b_base_k = torch.zeros((bsz, t_max, top_k), dtype=torch.float32, device=device)
        b_cand = torch.zeros(
            (bsz, t_max, top_k, f_cand), dtype=torch.float32, device=device
        )
        b_step = torch.zeros((bsz, t_max, f_step), dtype=torch.float32, device=device)
        b_valid = torch.ones((bsz, t_max, top_k), dtype=torch.bool, device=device)
        b_base_full = torch.zeros(
            (bsz, t_max, constants.N_ARROW_CLASSES), dtype=torch.float32, device=device
        )
        b_top_idx = torch.zeros((bsz, t_max, top_k), dtype=torch.int64, device=device)
        b_tgt = torch.full((bsz, t_max), -100, dtype=torch.int64, device=device)
        b_tw = torch.ones((bsz, t_max), dtype=torch.float32, device=device)
        for r_i, it in enumerate(grp):
            ln = int(it["targets"].shape[0])
            if ln == 0:
                continue
            b_base_k[r_i, :ln] = it["base_lp_topk"]
            b_cand[r_i, :ln] = it["cand_xf"]
            b_step[r_i, :ln] = it["step_xf"]
            b_valid[r_i, :ln] = it["cand_valid"]
            b_base_full[r_i, :ln] = it["base_lp_full"]
            b_top_idx[r_i, :ln] = it["top_idx"]
            b_tgt[r_i, :ln] = it["targets"]
            b_tw[r_i, :ln] = it["traj_weights"]
        prebuilt.append(
            (b_base_k, b_cand, b_step, b_valid, b_base_full, b_top_idx, b_tgt, b_tw)
        )
    return prebuilt


def _item_to_device_tensors(
    it: dict[str, Any],
    *,
    device: torch.device,
) -> dict[str, torch.Tensor]:
    """Transfer a NumPy chart feature dict onto ``device`` once for reuse."""
    ln = int(it["targets"].shape[0])
    tw_arr = (
        np.asarray(it["traj_weights"], dtype=np.float32)
        if "traj_weights" in it
        else np.ones((ln,), dtype=np.float32)
    )
    return {
        "base_lp_topk": torch.from_numpy(
            np.asarray(it["base_lp_topk"], dtype=np.float32)
        ).to(device),
        "cand_xf": torch.from_numpy(np.asarray(it["cand_xf"], dtype=np.float32)).to(
            device
        ),
        "step_xf": torch.from_numpy(np.asarray(it["step_xf"], dtype=np.float32)).to(
            device
        ),
        "cand_valid": torch.from_numpy(np.asarray(it["cand_valid"], dtype=bool)).to(
            device
        ),
        "base_lp_full": torch.from_numpy(
            np.asarray(it["base_lp_full"], dtype=np.float32)
        ).to(device),
        "top_idx": torch.from_numpy(np.asarray(it["top_idx"], dtype=np.int64)).to(
            device
        ),
        "targets": torch.from_numpy(np.asarray(it["targets"], dtype=np.int64)).to(
            device
        ),
        "traj_weights": torch.from_numpy(tw_arr).to(device),
    }


def _pack_val_batches(
    val_items: collections.abc.Sequence[dict[str, Any]],
    *,
    top_k: int,
    f_cand: int,
    f_step: int,
    device: torch.device,
) -> list[
    tuple[
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        list[tuple[int, int]],
    ]
]:
    """Pre-pack validation charts onto ``device`` for batched causal evaluation."""
    if not val_items:
        return []
    val_bs = max(1, min(16, len(val_items)))
    indexed = sorted(
        enumerate(val_items),
        key=lambda pair: int(pair[1]["targets"].shape[0]),
    )
    out: list[
        tuple[
            torch.Tensor,
            torch.Tensor,
            torch.Tensor,
            torch.Tensor,
            torch.Tensor,
            torch.Tensor,
            list[tuple[int, int]],
        ]
    ] = []
    for i in range(0, len(indexed), val_bs):
        grp = indexed[i : i + val_bs]
        bsz = len(grp)
        t_max = max(int(it["targets"].shape[0]) for _, it in grp)
        b_base_k = np.zeros((bsz, t_max, top_k), dtype=np.float32)
        b_cand = np.zeros((bsz, t_max, top_k, f_cand), dtype=np.float32)
        b_step = np.zeros((bsz, t_max, f_step), dtype=np.float32)
        b_valid = np.ones((bsz, t_max, top_k), dtype=bool)
        b_base_full = np.zeros(
            (bsz, t_max, constants.N_ARROW_CLASSES), dtype=np.float32
        )
        b_top_idx = np.zeros((bsz, t_max, top_k), dtype=np.int64)
        meta: list[tuple[int, int]] = []
        for r_i, (orig_idx, it) in enumerate(grp):
            ln = int(it["targets"].shape[0])
            meta.append((orig_idx, ln))
            if ln == 0:
                continue
            b_base_k[r_i, :ln] = it["base_lp_topk"]
            b_cand[r_i, :ln] = it["cand_xf"]
            b_step[r_i, :ln] = it["step_xf"]
            b_valid[r_i, :ln] = it["cand_valid"]
            b_base_full[r_i, :ln] = it["base_lp_full"]
            b_top_idx[r_i, :ln] = it["top_idx"]
        out.append(
            (
                torch.from_numpy(b_base_k).to(device),
                torch.from_numpy(b_cand).to(device),
                torch.from_numpy(b_step).to(device),
                torch.from_numpy(b_valid).to(device),
                torch.from_numpy(b_base_full).to(device),
                torch.from_numpy(b_top_idx).to(device),
                meta,
            )
        )
    return out


def train_meta_stacker_fold(
    train_items: collections.abc.Sequence[dict[str, Any]],
    val_items: collections.abc.Sequence[dict[str, Any]],
    *,
    n_models: int,
    top_k: int,
    seq_dim: int,
    model_families: collections.abc.Sequence[str],
    model_backbones: collections.abc.Sequence[str],
    use_kind_calibration_features: bool,
    weights: collections.abc.Sequence[float],
    epochs: int,
    lr: float,
    weight_decay: float,
    dropout: float,
    batch_charts: int,
    seed: int,
    device: torch.device,
    loss_cfg: MetaStackerLossConfig | None = None,
    rollout_ss_prob: float = 0.0,
    rollout_chart_frac: float = 0.25,
    rollout_stochastic: bool = False,
    stage1_jitter_cfg: Stage1JitterConfig | None = None,
) -> tuple[
    list[np.ndarray], list[list[np.ndarray]], meta_stacker.CausalEnsembleMetaStacker
]:
    """Train one meta-stacker fold with optional Stage-1 jittered rollout and DPO.

    Args:
        train_items: Pre-extracted training chart dictionaries.
        val_items: Pre-extracted validation chart dictionaries.
        n_models: Number of Stage-2 ensemble members.
        top_k: Candidate slate size ``K``.
        seq_dim: Hidden dimension of the causal GRU.
        model_families: Ensemble model family names.
        model_backbones: Ensemble audio backbone tags.
        use_kind_calibration_features: Whether note-kind calibration features
            are active.
        weights: Normalized base ensemble weights.
        epochs: Number of training epochs.
        lr: AdamW learning rate.
        weight_decay: AdamW weight decay.
        dropout: Dropout rate.
        batch_charts: Target mini-batch size in charts.
        seed: Deterministic random seed for model init, jitter, and rollout.
        device: PyTorch compute device.
        loss_cfg: Optional :class:`MetaStackerLossConfig`.
        rollout_ss_prob: Target scheduled-sampling probability at final epoch.
        rollout_chart_frac: Fraction of training charts augmented per epoch when
            rollout or Stage-1 jitter is active.
        rollout_stochastic: Sample rollout actions stochastically vs argmax.
        stage1_jitter_cfg: Optional :class:`Stage1JitterConfig` for opt-in
            Stage-1 timing jitter and onset drop/insertion augmentation.

    Returns:
        Tuple ``(final_val_logits, val_logits_by_epoch, trained_model)``.
    """
    eff_loss_cfg = loss_cfg if loss_cfg is not None else MetaStackerLossConfig()
    jitter_active = stage1_jitter_cfg is not None and stage1_jitter_cfg.is_active
    cand_tr = np.concatenate([it["cand_xf"] for it in train_items], axis=0)
    step_tr = np.concatenate([it["step_xf"] for it in train_items], axis=0)
    mu_xf = cand_tr.mean(axis=(0, 1)).astype(np.float32)
    sd_xf = np.maximum(cand_tr.std(axis=(0, 1)), 1e-5).astype(np.float32)
    mu_sc = step_tr.mean(axis=0).astype(np.float32)
    sd_sc = np.maximum(step_tr.std(axis=0), 1e-5).astype(np.float32)
    f_cand = int(cand_tr.shape[-1])
    f_step = int(step_tr.shape[-1])
    eff_bs = max(1, min(int(batch_charts), max(1, len(train_items) // 4)))

    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(int(seed))
        mdl = meta_stacker.CausalEnsembleMetaStacker(
            n_models=n_models,
            top_k=top_k,
            seq_dim=seq_dim,
            model_families=model_families,
            model_backbones=model_backbones,
            use_kind_calibration_features=use_kind_calibration_features,
            weights=weights,
            dropout=dropout,
        ).to(device)
        mdl.set_normalization(mu_xf, sd_xf, mu_sc, sd_sc)

        opt = torch.optim.AdamW(
            mdl.parameters(), lr=float(lr), weight_decay=float(weight_decay)
        )
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(
            opt, T_max=max(1, int(epochs)), eta_min=float(lr) * 0.1
        )

        train_gpu_items = [
            _item_to_device_tensors(it, device=device) for it in train_items
        ]
        need_rollout_ever = jitter_active or float(rollout_ss_prob) > 0.0
        cached_top_w = (
            [_top_w_from_base_lp_topk(it["base_lp_topk"]) for it in train_items]
            if need_rollout_ever
            else []
        )
        tf_prebuilt = _pack_gpu_batches(
            train_gpu_items,
            top_k=top_k,
            f_cand=f_cand,
            f_step=f_step,
            eff_bs=eff_bs,
            device=device,
        )
        val_batches = _pack_val_batches(
            val_items,
            top_k=top_k,
            f_cand=f_cand,
            f_step=f_step,
            device=device,
        )

        val_logits_by_epoch: list[list[np.ndarray]] = []
        rng = np.random.default_rng(int(seed))
        for ep_i in range(int(epochs)):
            use_rollout_ss = float(rollout_ss_prob) > 0.0 and ep_i >= 1
            if jitter_active or use_rollout_ss:
                cur_ss = (
                    float(rollout_ss_prob) * (float(ep_i) / float(max(1, epochs - 1)))
                    if use_rollout_ss
                    else 0.0
                )
                n_roll = max(
                    1, int(round(len(train_items) * float(rollout_chart_frac)))
                )
                roll_indices = {
                    int(idx)
                    for idx in rng.choice(
                        len(train_items),
                        size=min(n_roll, len(train_items)),
                        replace=False,
                    )
                }

                ep_gpu_items: list[dict[str, torch.Tensor] | None] = list(
                    train_gpu_items
                )
                roll_specs: list[_RolloutChartSpec] = []
                roll_target_indices: list[int] = []
                for idx_it in sorted(roll_indices):
                    it = train_items[idx_it]
                    (
                        eff_logits,
                        eff_chart,
                        has_struct,
                        keep_idx,
                        ins_out_idx,
                        jittered_dt,
                    ) = _apply_stage1_chart_jitter_with_map(
                        it["per_model_logits"],
                        it["chart"],
                        jitter_cfg=stage1_jitter_cfg,
                        rng=rng,
                    )
                    n_steps = int(eff_chart.n_steps)
                    gt_codes = np.asarray(eff_chart.arrow_codes, dtype=np.int64)
                    traj_w = compute_trajectory_step_weights(
                        gt_codes, hold_span_bonus=float(eff_loss_cfg.hold_span_bonus)
                    )
                    has_invalid_gt = bool(
                        np.any((gt_codes < 0) | (gt_codes >= constants.N_ARROW_CLASSES))
                    )
                    static = _build_static_from_cached_item(
                        it,
                        cached_top_w[idx_it],
                        eff_logits,
                        eff_chart,
                        model=mdl,
                        keep_idx=keep_idx,
                        ins_out_idx=ins_out_idx,
                        jittered_dt=jittered_dt,
                    )
                    if n_steps == 0 or (
                        cur_ss <= 0.0 and not has_struct and not has_invalid_gt
                    ):
                        if not jittered_dt and not has_struct:
                            continue
                        refreshed = _refresh_gt_dynamic_features(
                            static,
                            eff_chart,
                            gt_codes,
                            traj_w,
                            n_models=n_models,
                            use_kind_calibration_features=use_kind_calibration_features,
                        )
                        ep_gpu_items[idx_it] = _item_to_device_tensors(
                            refreshed, device=device
                        )
                    else:
                        use_pred_mask = (
                            rng.random(n_steps) < cur_ss
                            if cur_ss > 0.0
                            else np.zeros((n_steps,), dtype=bool)
                        )
                        roll_specs.append(
                            _RolloutChartSpec(
                                static=static,
                                chart=eff_chart,
                                gt_codes=gt_codes,
                                traj_w=traj_w,
                                use_pred_mask=use_pred_mask,
                            )
                        )
                        roll_target_indices.append(idx_it)

                if roll_specs:
                    rolled_gpu = _run_batched_rollout(
                        mdl,
                        roll_specs,
                        sample_stochastic=bool(rollout_stochastic),
                        rng=rng,
                        return_cpu=False,
                    )
                    for idx_it, rolled_dict in zip(
                        roll_target_indices, rolled_gpu, strict=True
                    ):
                        ep_gpu_items[idx_it] = rolled_dict

                prebuilt = _pack_gpu_batches(
                    [it for it in ep_gpu_items if it is not None],
                    top_k=top_k,
                    f_cand=f_cand,
                    f_step=f_step,
                    eff_bs=eff_bs,
                    device=device,
                )
            else:
                prebuilt = tf_prebuilt

            mdl.train()
            for b_idx in rng.permutation(len(prebuilt)):
                t_bk, t_c, t_s, t_v, t_bf, t_ti, t_y, t_tw = prebuilt[int(b_idx)]
                opt.zero_grad(set_to_none=True)
                delta_z = mdl(t_bk, t_c, t_s, cand_valid_mask=t_v)
                full_logits = mdl.apply_full_logits(t_bf, t_ti, delta_z)
                loss = compute_meta_stacker_loss(
                    full_logits,
                    t_bf,
                    t_y,
                    loss_cfg=eff_loss_cfg,
                    traj_weights=t_tw,
                )
                loss.backward()
                torch.nn.utils.clip_grad_norm_(mdl.parameters(), 1.0)
                opt.step()
            sched.step()

            if val_batches:
                mdl.eval()
                ep_val: list[np.ndarray] = [
                    np.empty((0, constants.N_ARROW_CLASSES), dtype=np.float32)
                    for _ in range(len(val_items))
                ]
                with torch.no_grad():
                    for b_bk, b_c, b_s, b_v, b_bf, b_ti, meta in val_batches:
                        delta_z = mdl(b_bk, b_c, b_s, cand_valid_mask=b_v)
                        full_l = mdl.apply_full_logits(b_bf, b_ti, delta_z)
                        full_np = full_l.detach().cpu().numpy().astype(np.float32)
                        for r_i, (orig_idx, ln) in enumerate(meta):
                            ep_val[orig_idx] = full_np[r_i, :ln].copy()
                val_logits_by_epoch.append(ep_val)

    final_val = val_logits_by_epoch[-1] if val_logits_by_epoch else []
    mdl.eval()
    return final_val, val_logits_by_epoch, mdl


__all__ = [
    "MetaStackerLossConfig",
    "Stage1JitterConfig",
    "apply_stage1_chart_jitter",
    "build_rollout_chart_item",
    "compute_logits_metrics",
    "compute_meta_stacker_loss",
    "compute_trajectory_step_weights",
    "pack_meta_stacker_batches",
    "train_meta_stacker_fold",
]
